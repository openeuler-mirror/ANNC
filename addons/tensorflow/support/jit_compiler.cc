#include "jit_compiler.h"

#include <dlfcn.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>
#include <vector>

#include "Support/CheckpointReader.h"

namespace annc {
namespace jit {
namespace {

namespace fs = std::filesystem;

template <typename... Args>
std::string ErrorMessage(const Args&... args) {
  std::ostringstream message;
  (message << ... << args);
  return message.str();
}

void LogJitMessage(AnncJitLogCallback log, void* context, int warning,
                   const std::string& message) {
  if (log) log(context, warning, message.c_str());
}

bool EnvFlagEnabled(const char* name) {
  const char* value = std::getenv(name);
  return value && value[0] != '\0' && std::strcmp(value, "0") != 0 &&
         std::strcmp(value, "false") != 0 && std::strcmp(value, "FALSE") != 0;
}

bool AnncVerboseEnabled() { return EnvFlagEnabled("ANNC_VERBOSE"); }

std::string AnncToolPath(const char* tool_name) {
  constexpr char kDefaultPipelinePath[] = "/usr/local/bin/annc-tf-pipeline";
  const char* configured_pipeline = std::getenv("ANNC_PIPELINE_PATH");
  fs::path pipeline_path = configured_pipeline && configured_pipeline[0] != '\0'
                               ? configured_pipeline
                               : kDefaultPipelinePath;
  if (!pipeline_path.has_parent_path()) return tool_name;
  return (pipeline_path.parent_path() / tool_name).string();
}

std::string CreateJitWorkDir(std::string* work_dir) {
  std::error_code ec;
  const char* configured_work_dir = std::getenv("ANNC_WORK_DIR");
  fs::path base = configured_work_dir && configured_work_dir[0] != '\0'
                      ? fs::path(configured_work_dir)
                      : fs::temp_directory_path(ec);
  if (ec) {
    return ErrorMessage("Cannot resolve ANNC JIT temporary directory: ",
                        ec.message());
  }
  fs::create_directories(base, ec);
  if (ec) {
    return ErrorMessage("Cannot create ANNC JIT work root ", base.string(),
                        ": ", ec.message());
  }

  std::string path_template = (base / "annc_jit_XXXXXX").string();
  std::vector<char> writable(path_template.begin(), path_template.end());
  writable.push_back('\0');
  char* created = mkdtemp(writable.data());
  if (!created) {
    return ErrorMessage("Cannot create ANNC JIT work directory under ",
                        base.string(), ": ", std::strerror(errno));
  }
  *work_dir = created;
  return "";
}

std::string WriteRuntimeShapeSpec(
    const std::string& path, const std::string& kernel_name,
    const std::vector<std::vector<int64_t>>& argument_shapes) {
  nlohmann::json json;
  json["kernel_name"] = kernel_name;
  json["arguments"] = nlohmann::json::array();
  for (size_t i = 0; i < argument_shapes.size(); ++i) {
    json["arguments"].push_back({{"index", i}, {"shape", argument_shapes[i]}});
  }

  std::ofstream output(path);
  if (!output.is_open()) {
    return ErrorMessage("Cannot create ANNC JIT shape spec ", path, ": ",
                        std::strerror(errno));
  }
  output << json.dump(2) << '\n';
  output.close();
  if (!output) {
    return ErrorMessage("Failed to write ANNC JIT shape spec ", path);
  }
  return "";
}

std::string RunJitTool(const std::vector<std::string>& args,
                       const char* tool_name, AnncJitLogCallback log,
                       void* log_context, AnncJitStatus* result_status) {
  *result_status = ANNC_JIT_INTERNAL;
  if (args.empty() || args.front().empty()) {
    *result_status = ANNC_JIT_INVALID_ARGUMENT;
    return ErrorMessage("Missing executable for ", tool_name);
  }

  int timeout_seconds = 300;
  const char* configured_timeout = std::getenv("ANNC_TIMEOUT");
  if (configured_timeout) {
    errno = 0;
    char* end = nullptr;
    const long parsed = std::strtol(configured_timeout, &end, 10);
    if (errno == 0 && end != configured_timeout && *end == '\0' && parsed > 0 &&
        parsed <= std::numeric_limits<int>::max()) {
      timeout_seconds = static_cast<int>(parsed);
    } else {
      LogJitMessage(log, log_context, 1,
                    ErrorMessage("Invalid ANNC_TIMEOUT: ", configured_timeout,
                                 "; using ", timeout_seconds));
    }
  }

  if (AnncVerboseEnabled()) {
    LogJitMessage(log, log_context, 0,
                  ErrorMessage("[ANNC-JIT-TRACE] ", tool_name,
                               " begin executable=", args.front(),
                               " argc=", args.size()));
  }

  // Any change here must be mirrored in the other three TensorFlow launch
  // sites:
  //   addons/tensorflow/plugin/optimizer.cc
  //   addons/tensorflow/support/jit_compiler.cc
  //   tensorflow_addons/annc_fused_op_jit.cc
  //   tensorflow_addons/annc_optimizer.cc
  // Build both vectors before spawning: a fork child of a multithreaded process
  // must not allocate or modify the environment before exec.
  std::vector<char*> argv;
  argv.reserve(args.size() + 1);
  for (const std::string& arg : args) {
    argv.push_back(const_cast<char*>(arg.c_str()));
  }
  argv.push_back(nullptr);
  std::vector<char*> envp;
  for (char** env = environ; env && *env; ++env) {
    if (std::strncmp(*env, "LD_PRELOAD=", 11) != 0) envp.push_back(*env);
  }
  envp.push_back(nullptr);

  pid_t pid;
  int spawn_error = posix_spawnp(&pid, argv[0], nullptr, nullptr,
                                 argv.data(), envp.data());
  if (spawn_error == ENOEXEC) {
    constexpr char kShell[] = "/bin/sh";
    constexpr char kShellCommand[] = "exec \"$0\" \"$@\"";
    std::vector<char*> shell_argv = {
        const_cast<char*>(kShell), const_cast<char*>("-c"),
        const_cast<char*>(kShellCommand), argv.front()};
    shell_argv.insert(shell_argv.end(), argv.begin() + 1, argv.end());
    spawn_error = posix_spawn(&pid, kShell, nullptr, nullptr,
                              shell_argv.data(), envp.data());
  }
  if (spawn_error != 0) {
    return ErrorMessage("Failed to spawn ", tool_name, ": ",
                        std::strerror(spawn_error));
  }

  int status = 0;
  pid_t waited;
  const auto start = std::chrono::steady_clock::now();
  for (;;) {
    waited = waitpid(pid, &status, WNOHANG);
    if (waited > 0 || (waited < 0 && errno != EINTR)) break;

    const auto elapsed = std::chrono::steady_clock::now() - start;
    if (elapsed >= std::chrono::seconds(timeout_seconds)) {
      kill(pid, SIGKILL);
      do {
        waited = waitpid(pid, &status, 0);
      } while (waited < 0 && errno == EINTR);
      return ErrorMessage(tool_name, " timed out after ", timeout_seconds, "s");
    }
    usleep(100000);
  }
  if (waited < 0) {
    return ErrorMessage("Failed to wait for ", tool_name, ": ",
                        std::strerror(errno));
  }
  if (WIFEXITED(status) && WEXITSTATUS(status) == 0) {
    *result_status = ANNC_JIT_OK;
    return "";
  }
  if (WIFEXITED(status)) {
    return ErrorMessage(tool_name, " exited with code ", WEXITSTATUS(status));
  }
  if (WIFSIGNALED(status)) {
    return ErrorMessage(tool_name, " terminated by signal ", WTERMSIG(status));
  }
  return ErrorMessage(tool_name, " did not exit normally");
}

}  // namespace

static void CleanupAnncJitWorkDir(std::string& work_dir,
                                  AnncJitLogCallback log, void* log_context) {
  if (work_dir.empty() || EnvFlagEnabled("ANNC_KEEP_TEMPS")) return;
  std::error_code ec;
  fs::remove_all(work_dir, ec);
  if (ec) {
    LogJitMessage(log, log_context, 1,
                  ErrorMessage("[ANNC-JIT] failed to remove work directory ",
                               work_dir, ": ", ec.message()));
  }
  // Failure cleanup runs while the borrowed log callback is valid; the handle
  // destructor must not repeat it after returning to the caller.
  work_dir.clear();
}

std::vector<std::string> ReadAnncJitInputNames(
    const std::string& atir_module_path, const std::string& kernel_name,
    const std::string& template_fingerprint, int num_constants, int num_fixed,
    int num_dynamic, AnncJitLogCallback log, void* log_context) {
  const char* checkpoint = std::getenv("ANNC_DEMO_CHECKPOINT_DIR");
  if (!checkpoint || !*checkpoint || num_constants + num_fixed == 0) return {};
  std::string work_dir;
  std::string error = CreateJitWorkDir(&work_dir);
  AnncJitStatus status = ANNC_JIT_OK;
  if (!error.empty()) {
    LogJitMessage(log, log_context, 1,
                  "[ANNC-JIT] prepack admission unavailable: " + error);
    return {};
  }
  const std::string metadata_path =
      (fs::path(work_dir) / "fusion_metadata.json").string();
  error = RunJitTool({AnncToolPath("annc-fusion-metadata"), atir_module_path,
                      "-o", metadata_path},
                     "annc-fusion-metadata", log, log_context, &status);
  std::vector<std::string> names;
  if (error.empty()) {
    try {
      std::ifstream input(metadata_path);
      nlohmann::json metadata;
      input >> metadata;
      const nlohmann::json* selected = nullptr;
      for (const auto& fusion : metadata.at("fusions")) {
        if (fusion.at("kernel_name") != kernel_name) continue;
        if (selected) throw std::runtime_error("duplicate kernel metadata");
        selected = &fusion;
      }
      if (!selected ||
          selected->at("template_fingerprint") != template_fingerprint)
        throw std::runtime_error("kernel metadata identity mismatch");
      const char* roles[] = {"constant", "fixed", "dynamic"};
      const int counts[] = {num_constants, num_fixed, num_dynamic};
      for (int role = 0; role < 3; ++role) {
        const size_t start = names.size();
        for (const auto& arg : selected->at("args")) {
          if (arg.at("role") == roles[role])
            names.push_back(arg.at("tf_name").get<std::string>());
        }
        if (names.size() - start != static_cast<size_t>(counts[role]))
          throw std::runtime_error("kernel metadata input count mismatch");
      }
    } catch (const std::exception& exception) {
      error = std::string("Invalid JIT input metadata: ") + exception.what();
    }
  }
  CleanupAnncJitWorkDir(work_dir, log, log_context);
  if (!error.empty()) {
    LogJitMessage(log, log_context, 1,
                  "[ANNC-JIT] prepack admission unavailable: " + error);
    return {};
  }
  return names;
}

void FindImmutableInputs(const std::string& atir_path,
                         const std::string& kernel_name,
                         const std::string& fingerprint, int constants,
                         int fixed, int dynamic, const size_t* input_bytes,
                         uint8_t* eligible, AnncJitLogCallback log,
                         void* log_context) {
  const auto names =
      ReadAnncJitInputNames(atir_path, kernel_name, fingerprint, constants,
                            fixed, dynamic, log, log_context);
  if (names.size() != static_cast<size_t>(constants + fixed + dynamic)) return;
  annc::constant_folding::RhsDataLoader loader;
  std::vector<uint8_t> bytes;
  for (int i = 0; i < constants + fixed; ++i) {
    if (!input_bytes[i]) continue;
    std::string name = names[i];
    const auto colon = name.rfind(':');
    if (colon != std::string::npos) {
      if (name.substr(colon) != ":0") continue;
      name.resize(colon);
    }
    eligible[i] = loader.load(name, bytes) && bytes.size() == input_bytes[i];
  }
}

AnncJitStatus CompileAnncJitKernel(const JitCompileRequest& request,
                                   AnncJitKernel* kernel) {
  kernel->keep_temps = EnvFlagEnabled("ANNC_KEEP_TEMPS");
  std::string& work_dir = kernel->work_dir;
  std::string& error = kernel->error;
  error = CreateJitWorkDir(&work_dir);
  if (!error.empty()) return ANNC_JIT_INTERNAL;

  if (AnncVerboseEnabled()) {
    LogJitMessage(request.log, request.log_context, 0,
                  ErrorMessage("[ANNC-JIT-TRACE] work directory created path=",
                               work_dir, " kernel=", request.kernel_name));
  }

  fs::path work(work_dir);
  const std::string shape_spec = (work / "runtime_shapes.json").string();
  const std::string lowered_mlir = (work / "kernel_lowered.mlir").string();
  const std::string packed_rhs_c = (work / "kernel_packed_rhs.c").string();
  const std::string so_path = (work / "kernel.so").string();
  const std::string input_spec = (work / "immutable_inputs.json").string();
  if (request.enable_prepack) {
    std::ofstream manifest(input_spec);
    manifest << nlohmann::json(request.immutable_arguments).dump();
    manifest.close();
    if (!manifest) {
      error = "Cannot write JIT immutable input manifest";
      CleanupAnncJitWorkDir(work_dir, request.log, request.log_context);
      return ANNC_JIT_INTERNAL;
    }
  }
  error = WriteRuntimeShapeSpec(shape_spec, request.kernel_name,
                                request.argument_shapes);
  if (!error.empty()) {
    CleanupAnncJitWorkDir(work_dir, request.log, request.log_context);
    return ANNC_JIT_INTERNAL;
  }
  if (AnncVerboseEnabled()) {
    LogJitMessage(
        request.log, request.log_context, 0,
        ErrorMessage(
            "[ANNC-JIT-TRACE] runtime shape spec written path=", shape_spec,
            " arguments=", request.argument_shapes.size()));
  }

  std::string gemm_pipeline_arg = "--annc-aarch64-gemm-pipeline";
#ifdef ANNC_ENABLE_KDNN_ADAPTOR
  const std::string fast_codegen_arg = "--annc-fast-codegen=enable-kdnn=true";
#else
  const std::string fast_codegen_arg = "--annc-fast-codegen";
#endif
  std::string gemm_pipeline_options;
  if (request.enable_prepack)
    gemm_pipeline_options =
        "packed-c=" + packed_rhs_c + " jit-inputs=" + input_spec;
  if (request.intra_thread_count > 0) {
    if (!gemm_pipeline_options.empty()) gemm_pipeline_options += " ";
    gemm_pipeline_options +=
        "intra-thread-count=" + std::to_string(request.intra_thread_count);
  }
  if (!gemm_pipeline_options.empty()) {
    gemm_pipeline_arg += "=" + gemm_pipeline_options;
  }
  std::vector<std::string> asm_args = {
      AnncToolPath("annc-asm"),
      request.atir_module_path,
      "--annc-select-kernel=kernel-name=" + request.kernel_name,
#ifdef ANNC_ENABLE_TF2ATIR_V2
      "--shape-legalize-to-stablehlo",
      "--reconcile-unrealized-casts",
      "--annc-specialize-shapes=shape-spec=" + shape_spec,
#else
      "--atir-specialize-shapes=shape-spec=" + shape_spec,
#endif
      fast_codegen_arg,
      gemm_pipeline_arg,
      "-o",
      lowered_mlir,
  };
  AnncJitStatus status;
  error = RunJitTool(asm_args, "annc-asm", request.log, request.log_context,
                     &status);
  if (!error.empty()) {
    CleanupAnncJitWorkDir(work_dir, request.log, request.log_context);
    return status;
  }
  if (AnncVerboseEnabled()) {
    LogJitMessage(request.log, request.log_context, 0,
                  ErrorMessage("[ANNC-JIT-TRACE] annc-asm completed output=",
                               lowered_mlir));
  }

  std::vector<std::string> link_args = {
      AnncToolPath("annc"), lowered_mlir, "--shared", "-o", so_path};
  if (request.enable_prepack) {
    link_args.push_back("--packed-rhs-c");
    link_args.push_back(packed_rhs_c);
  }
  error = RunJitTool(link_args, "annc", request.log, request.log_context, &status);
  if (!error.empty()) {
    CleanupAnncJitWorkDir(work_dir, request.log, request.log_context);
    return status;
  }
  if (AnncVerboseEnabled()) {
    LogJitMessage(
        request.log, request.log_context, 0,
        ErrorMessage("[ANNC-JIT-TRACE] annc completed output=", so_path));
  }

  if (AnncVerboseEnabled()) {
    LogJitMessage(request.log, request.log_context, 0,
                  ErrorMessage("[ANNC-JIT-TRACE] dlopen begin path=", so_path));
  }
  kernel->shared_library_path = so_path;
  void* handle = dlopen(so_path.c_str(), RTLD_NOW | RTLD_LOCAL);
  kernel->library_handle = handle;
  if (!handle) {
    const char* detail = dlerror();
    error = ErrorMessage("Cannot load JIT library ", so_path, ": ",
                         detail ? detail : "<null>");
    CleanupAnncJitWorkDir(work_dir, request.log, request.log_context);
    return ANNC_JIT_NOT_FOUND;
  }
  if (AnncVerboseEnabled()) {
    LogJitMessage(request.log, request.log_context, 0,
                  ErrorMessage("[ANNC-JIT-TRACE] dlopen completed path=",
                               so_path, " handle=", handle));
  }
  const std::string symbol_name = "_mlir_ciface_" + request.kernel_name;
  dlerror();
  void* kernel_function = dlsym(handle, symbol_name.c_str());
  const char* symbol_error = dlerror();
  if (symbol_error || !kernel_function) {
    error = ErrorMessage("Cannot find symbol ", symbol_name, " in ", so_path,
                         ": ", symbol_error ? symbol_error : "<null>");
    dlclose(handle);
    kernel->library_handle = nullptr;
    CleanupAnncJitWorkDir(work_dir, request.log, request.log_context);
    return ANNC_JIT_NOT_FOUND;
  }
  if (AnncVerboseEnabled()) {
    LogJitMessage(
        request.log, request.log_context, 0,
        ErrorMessage("[ANNC-JIT-TRACE] kernel symbol resolved symbol=",
                     symbol_name, " address=", kernel_function));
  }
  void* set_thread_pool = dlsym(handle, "annc_set_current_threadpool");
  void* get_thread_pool = dlsym(handle, "annc_get_current_threadpool");
  if (!set_thread_pool || !get_thread_pool) {
    set_thread_pool = nullptr;
    get_thread_pool = nullptr;
  }
  if (request.enable_prepack) {
    auto getter = reinterpret_cast<AnncGetPackedRhsSpecs>(
        dlsym(handle, "annc_jit_packed_rhs_v1"));
    auto prepare = reinterpret_cast<AnncPreparePackedRhs>(
        dlsym(handle, "annc_jit_prepare_rhs_v1"));
    int64_t count = -1;
    const auto* specs = getter ? getter(&count) : nullptr;
    if (!specs || !prepare || count < 0 ||
        static_cast<size_t>(count) > request.immutable_arguments.size()) {
      error = "Missing or invalid JIT packed RHS ABI v1";
      dlclose(handle);
      kernel->library_handle = nullptr;
      CleanupAnncJitWorkDir(work_dir, request.log, request.log_context);
      return ANNC_JIT_INTERNAL;
    }
    kernel->packed_rhs_specs = specs;
    kernel->packed_rhs_count = static_cast<size_t>(count);
    kernel->prepare_rhs = prepare;
  }
  kernel->kernel_function = kernel_function;
  kernel->set_thread_pool_function = set_thread_pool;
  kernel->get_thread_pool_function = get_thread_pool;
  // The mapped kernel image stays pinned by dlopen and nothing reads the work
  // directory by path afterwards, so delete it eagerly: hosts that exit
  // without running destructors (e.g. main() ends with exit()) would
  // otherwise leak one directory per compiled kernel. CleanupAnncJitWorkDir
  // clears work_dir, making ~AnncJitKernel a no-op; ANNC_KEEP_TEMPS keeps
  // both the directory and the destructor path for debugging.
  CleanupAnncJitWorkDir(work_dir, request.log, request.log_context);
  return ANNC_JIT_OK;
}

}  // namespace jit
}  // namespace annc

AnncJitKernel::~AnncJitKernel() {
  if (library_handle) dlclose(library_handle);
  if (!keep_temps && !work_dir.empty()) {
    std::error_code error;
    std::filesystem::remove_all(work_dir, error);
  }
}
