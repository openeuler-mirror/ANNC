#include "annc_fused_op_jit.h"

#include <dlfcn.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <vector>

#include "tensorflow/core/lib/core/errors.h"
#include "tensorflow/core/platform/logging.h"

namespace tensorflow {
namespace {

namespace fs = std::filesystem;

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

Status CreateJitWorkDir(std::string* work_dir) {
  std::error_code ec;
  const char* configured_work_dir = std::getenv("ANNC_WORK_DIR");
  fs::path base = configured_work_dir && configured_work_dir[0] != '\0'
                      ? fs::path(configured_work_dir)
                      : fs::temp_directory_path(ec);
  if (ec) {
    return errors::Internal("Cannot resolve ANNC JIT temporary directory: ",
                            ec.message());
  }
  fs::create_directories(base, ec);
  if (ec) {
    return errors::Internal("Cannot create ANNC JIT work root ", base.string(),
                            ": ", ec.message());
  }

  std::string path_template = (base / "annc_jit_XXXXXX").string();
  std::vector<char> writable(path_template.begin(), path_template.end());
  writable.push_back('\0');
  char* created = mkdtemp(writable.data());
  if (!created) {
    return errors::Internal("Cannot create ANNC JIT work directory under ",
                            base.string(), ": ", std::strerror(errno));
  }
  *work_dir = created;
  return OkStatus();
}

Status WriteRuntimeShapeSpec(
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
    return errors::Internal("Cannot create ANNC JIT shape spec ", path, ": ",
                            std::strerror(errno));
  }
  output << json.dump(2) << '\n';
  output.close();
  if (!output) {
    return errors::Internal("Failed to write ANNC JIT shape spec ", path);
  }
  return OkStatus();
}

Status RunJitTool(const std::vector<std::string>& args, const char* tool_name) {
  if (args.empty() || args.front().empty()) {
    return errors::InvalidArgument("Missing executable for ", tool_name);
  }

  if (AnncVerboseEnabled()) {
    LOG(INFO) << "[ANNC-JIT-TRACE] " << tool_name
              << " begin executable=" << args.front()
              << " argc=" << args.size();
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
    return errors::Internal("Failed to spawn ", tool_name, ": ",
                            std::strerror(spawn_error));
  }

  int status = 0;
  pid_t waited;
  do {
    waited = waitpid(pid, &status, 0);
  } while (waited < 0 && errno == EINTR);
  if (waited < 0) {
    return errors::Internal("Failed to wait for ", tool_name, ": ",
                            std::strerror(errno));
  }
  if (WIFEXITED(status) && WEXITSTATUS(status) == 0) return OkStatus();
  if (WIFEXITED(status)) {
    return errors::Internal(tool_name, " exited with code ",
                            WEXITSTATUS(status));
  }
  if (WIFSIGNALED(status)) {
    return errors::Internal(tool_name, " terminated by signal ",
                            WTERMSIG(status));
  }
  return errors::Internal(tool_name, " did not exit normally");
}

}  // namespace

static void CleanupAnncJitWorkDir(const std::string& work_dir) {
  if (work_dir.empty() || EnvFlagEnabled("ANNC_KEEP_TEMPS")) return;
  std::error_code ec;
  fs::remove_all(work_dir, ec);
  if (ec) {
    LOG(WARNING) << "[ANNC-JIT] failed to remove work directory " << work_dir
                 << ": " << ec.message();
  }
}

std::vector<std::string> ReadAnncJitInputNames(
    const std::string& atir_module_path, const std::string& kernel_name,
    const std::string& template_fingerprint, int num_constants, int num_fixed,
    int num_dynamic) {
  const char* checkpoint = std::getenv("ANNC_DEMO_CHECKPOINT_DIR");
  if (!checkpoint || !*checkpoint || num_constants + num_fixed == 0) return {};
  std::string work_dir;
  Status status = CreateJitWorkDir(&work_dir);
  if (!status.ok()) {
    LOG(WARNING) << "[ANNC-JIT] prepack admission unavailable: " << status;
    return {};
  }
  const std::string metadata_path =
      (fs::path(work_dir) / "fusion_metadata.json").string();
  status = RunJitTool({AnncToolPath("annc-fusion-metadata"), atir_module_path,
                       "-o", metadata_path},
                      "annc-fusion-metadata");
  std::vector<std::string> names;
  if (status.ok()) {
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
    } catch (const std::exception& error) {
      status =
          errors::InvalidArgument("Invalid JIT input metadata: ", error.what());
    }
  }
  CleanupAnncJitWorkDir(work_dir);
  if (!status.ok()) {
    LOG(WARNING) << "[ANNC-JIT] prepack admission unavailable: " << status;
    return {};
  }
  return names;
}

Status CompileAnncJitKernel(
    const AnncJitCompileRequest& request,
    std::shared_ptr<annc::jit::JitExecutable>* executable) {
  if (!executable) {
    return errors::InvalidArgument("Missing ANNC JIT executable output");
  }
  executable->reset();
  std::string work_dir;
  TF_RETURN_IF_ERROR(CreateJitWorkDir(&work_dir));

  if (AnncVerboseEnabled()) {
    LOG(INFO) << "[ANNC-JIT-TRACE] work directory created path=" << work_dir
              << " kernel=" << request.kernel_name;
  }

  fs::path work(work_dir);
  const std::string shape_spec = (work / "runtime_shapes.json").string();
  const std::string lowered_mlir = (work / "kernel_lowered.mlir").string();
  const std::string packed_rhs_c = (work / "kernel_packed_rhs.c").string();
  const std::string so_path = (work / "kernel.so").string();
  const std::string input_spec = (work / "immutable_inputs.json").string();
  if (request.enable_constant_folding) {
    std::ofstream manifest(input_spec);
    manifest << nlohmann::json(request.immutable_arguments).dump();
    manifest.close();
    if (!manifest) {
      CleanupAnncJitWorkDir(work_dir);
      return errors::Internal("Cannot write JIT immutable input manifest");
    }
  }
  Status status = WriteRuntimeShapeSpec(shape_spec, request.kernel_name,
                                        request.argument_shapes);
  if (!status.ok()) {
    CleanupAnncJitWorkDir(work_dir);
    return status;
  }
  if (AnncVerboseEnabled()) {
    LOG(INFO) << "[ANNC-JIT-TRACE] runtime shape spec written path="
              << shape_spec << " arguments=" << request.argument_shapes.size();
  }

  std::string gemm_pipeline_arg = "--annc-aarch64-gemm-pipeline";
#ifdef ANNC_ENABLE_KDNN_ADAPTOR
  const std::string fast_codegen_arg = "--annc-fast-codegen=enable-kdnn=true";
#else
  const std::string fast_codegen_arg = "--annc-fast-codegen";
#endif
  std::string gemm_pipeline_options;
  if (request.enable_constant_folding) {
    gemm_pipeline_options =
        "packed-c=" + packed_rhs_c + " jit-inputs=" + input_spec;
  }
  if (request.intra_thread_count > 0) {
    if (!gemm_pipeline_options.empty()) gemm_pipeline_options += " ";
    gemm_pipeline_options +=
        "intra-thread-count=" + std::to_string(request.intra_thread_count);
  }
  if (!gemm_pipeline_options.empty()) {
    gemm_pipeline_arg += "=" + gemm_pipeline_options;
  }
  std::vector<std::string> asm_args;
#ifdef ANNC_ENABLE_TF2ATIR_V2
  asm_args = {
      AnncToolPath("annc-asm"),
      request.atir_module_path,
      "--annc-select-kernel=kernel-name=" + request.kernel_name,
      "--shape-legalize-to-stablehlo",
      "--reconcile-unrealized-casts",
      "--annc-specialize-shapes=shape-spec=" + shape_spec,
      fast_codegen_arg,
      gemm_pipeline_arg,
      "-o",
      lowered_mlir,
  };
#else
  asm_args = {
      AnncToolPath("annc-asm"),
      request.atir_module_path,
      "--annc-select-kernel=kernel-name=" + request.kernel_name,
      "--atir-specialize-shapes=shape-spec=" + shape_spec,
      fast_codegen_arg,
      gemm_pipeline_arg,
      "-o",
      lowered_mlir,
  };
#endif
  status = RunJitTool(asm_args, "annc-asm");
  if (!status.ok()) {
    CleanupAnncJitWorkDir(work_dir);
    return status;
  }
  if (AnncVerboseEnabled()) {
    LOG(INFO) << "[ANNC-JIT-TRACE] annc-asm completed output=" << lowered_mlir;
  }

  std::vector<std::string> link_args = {
      AnncToolPath("annc"), lowered_mlir, "--shared", "-o", so_path};
  if (request.enable_constant_folding) {
    link_args.push_back("--packed-rhs-c");
    link_args.push_back(packed_rhs_c);
  }
  status = RunJitTool(link_args, "annc");
  if (!status.ok()) {
    CleanupAnncJitWorkDir(work_dir);
    return status;
  }
  if (AnncVerboseEnabled()) {
    LOG(INFO) << "[ANNC-JIT-TRACE] annc completed output=" << so_path;
  }

  if (AnncVerboseEnabled()) {
    LOG(INFO) << "[ANNC-JIT-TRACE] dlopen begin path=" << so_path;
  }
  void* handle = dlopen(so_path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!handle) {
    const char* error = dlerror();
    CleanupAnncJitWorkDir(work_dir);
    return errors::NotFound("Cannot load JIT library ", so_path, ": ",
                            error ? error : "<null>");
  }
  if (AnncVerboseEnabled()) {
    LOG(INFO) << "[ANNC-JIT-TRACE] dlopen completed path=" << so_path
              << " handle=" << handle;
  }
  const std::string symbol_name = "_mlir_ciface_" + request.kernel_name;
  dlerror();
  void* kernel_function = dlsym(handle, symbol_name.c_str());
  const char* symbol_error = dlerror();
  if (symbol_error || !kernel_function) {
    dlclose(handle);
    CleanupAnncJitWorkDir(work_dir);
    return errors::NotFound("Cannot find symbol ", symbol_name, " in ", so_path,
                            ": ", symbol_error ? symbol_error : "<null>");
  }
  if (AnncVerboseEnabled()) {
    LOG(INFO) << "[ANNC-JIT-TRACE] kernel symbol resolved symbol="
              << symbol_name << " address=" << kernel_function;
  }
  void* set_thread_pool = dlsym(handle, "annc_set_current_threadpool");
  void* get_thread_pool = dlsym(handle, "annc_get_current_threadpool");
  if (!set_thread_pool || !get_thread_pool) {
    set_thread_pool = nullptr;
    get_thread_pool = nullptr;
  }
  // The mapped kernel image stays pinned by dlopen and the packed-RHS specs
  // are copied into JitExecutable below, so the on-disk work directory is
  // deleted eagerly: hosts that exit without running destructors would
  // otherwise leak one directory per compiled kernel. Passing an empty
  // work_dir keeps the JitExecutable destructor a no-op; ANNC_KEEP_TEMPS
  // preserves the directory for debugging.
  const bool keep_temps = EnvFlagEnabled("ANNC_KEEP_TEMPS");
  if (!keep_temps) CleanupAnncJitWorkDir(work_dir);
  *executable = std::make_shared<annc::jit::JitExecutable>(
      keep_temps ? work_dir : std::string(), so_path, handle, kernel_function,
      set_thread_pool, get_thread_pool, keep_temps);
  if (request.enable_constant_folding) {
    auto getter = reinterpret_cast<AnncGetPackedRhsSpecs>(
        dlsym(handle, "annc_jit_packed_rhs_v1"));
    auto prepare = reinterpret_cast<AnncPreparePackedRhs>(
        dlsym(handle, "annc_jit_prepare_rhs_v1"));
    int64_t count = -1;
    const AnncPackedRhsSpec* specs = getter ? getter(&count) : nullptr;
    if (!specs || !prepare || count < 0 ||
        count > static_cast<int64_t>(request.immutable_arguments.size())) {
      executable->reset();
      return errors::Internal("Missing or invalid JIT packed RHS ABI v1");
    }
    for (int64_t i = 0; i < count; ++i) {
      if (!annc::jit::ValidatePackedRhsSpec(specs[i])) {
        executable->reset();
        return errors::Internal("Invalid JIT packed RHS layout");
      }
    }
    (*executable)->packed_rhs_specs.assign(specs, specs + count);
    (*executable)->prepare_rhs = prepare;
  }
  return OkStatus();
}

}  // namespace tensorflow
