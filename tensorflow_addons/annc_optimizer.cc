#include "annc_optimizer.h"

#include <sys/wait.h>
#include <unistd.h>
#include <fcntl.h>
#include <signal.h>
#include <spawn.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <random>
#include <vector>

#include "absl/strings/str_cat.h"

#include "graph_rewriter_entry.h"


namespace tensorflow {
namespace grappler {

namespace {

constexpr char kEnvEnable[] = "ANNC_ENABLE";
constexpr char kEnvPipelinePath[] = "ANNC_PIPELINE_PATH";
constexpr char kEnvWorkDir[] = "ANNC_WORK_DIR";
constexpr char kEnvBackend[] = "ANNC_BACKEND";
constexpr char kEnvVerbose[] = "ANNC_VERBOSE";
constexpr char kEnvTimeout[] = "ANNC_TIMEOUT";
constexpr char kEnvKeepTemps[] = "ANNC_KEEP_TEMPS";
constexpr char kEnvFusedOpPath[] = "ANNC_FUSED_OP_PATH";

constexpr int kDefaultTimeoutSeconds = 300;
constexpr char kDefaultTempDir[] = "/tmp";
constexpr char kDefaultPipelinePath[] = "/usr/local/bin/annc-tf-pipeline";
constexpr char kOutputPrefix[] = "tf_graph_output_";
constexpr char kDefaultWorkRoot[] = "annc_optimizer_work";

void AnncOptimizerLibraryAnchor() {}

bool GetEnvFlag(const char* name) {
  const char* val = getenv(name);
  if (!val) return false;
  return (val[0] == '1' || val[0] == 't' || val[0] == 'T' ||
          val[0] == 'y' || val[0] == 'Y');
}

std::string GetEnvStr(const char* name, const std::string& default_val = "") {
  const char* val = getenv(name);
  return val ? std::string(val) : default_val;
}

int GetEnvInt(const char* name, int default_val = 0) {
  const char* val = getenv(name);
  if (!val) return default_val;
  return std::stoi(val);
}

std::string SanitizePathComponent(const std::string& value) {
  std::string out;
  out.reserve(value.size());
  for (char c : value) {
    unsigned char uc = static_cast<unsigned char>(c);
    if (std::isalnum(uc) || c == '_' || c == '-' || c == '.') {
      out.push_back(c);
    } else {
      out.push_back('_');
    }
  }
  if (out.empty()) out = "graph";
  if (out.size() > 96) out.resize(96);
  return out;
}

bool IsRestoreFetch(const std::string& fetch) {
  std::string normalized = fetch;
  std::transform(normalized.begin(), normalized.end(), normalized.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  return normalized.find("restore") != std::string::npos;
}

bool ContainsAnncFusedNode(const GraphDef& graph) {
  return std::any_of(graph.node().begin(), graph.node().end(),
                     [](const NodeDef& node) {
                       return node.op() == "ANNCFused";
                     });
}

// v2 in-process rewrite (ANNC_V2_REWRITE_INPROC=1): loads the PRELOAD plugin
// libannc_graph_rewriter.so and calls its C entry; the plugin's TF/protobuf
// symbols are resolved by this process. Any failure logs a warning and falls
// back to the v1 pipeline path. The fusion metadata and kernel paths come
// from ANNC_V2_FUSION_METADATA / ANNC_V2_SHARED_LIB / ANNC_V2_ATIR_MODULE /
// ANNC_V2_KERNEL_NAME.
// Same-source declaration from graph_rewriter_entry.h; dlsym by
// kAnncRewriteEntryName and call through the declared signature so any
// drift between the plugin and this caller fails the build.
using AnncRewriteFn = decltype(&annc_rewrite_graphdef_in_place);

bool V2InprocRewriteEnabled() {
  const char* flag = std::getenv("ANNC_V2_REWRITE_INPROC");
  return flag != nullptr && std::string(flag) == "1";
}

bool V2RewriteGraphInPlace(GraphDef* graph, std::string* error) {
  // Plugin resolution, the same three levels as LoadFusedOpLibrary: the
  // ANNC_V2_GRAPH_REWRITER_PATH env, the directory this plugin lives in
  // (both plugins deploy side by side), then the bare soname for the loader
  // search path. Handle and entry pointer are cached across sessions;
  // deliberately never dlclose'd — unloading would invalidate the plugin's
  // static error buffer. A failed resolution allows retrying after the
  // deployment is fixed.
  static void* handle = nullptr;
  static AnncRewriteFn rewrite = nullptr;
  static bool resolved = false;
  if (!resolved) {
    std::string so_path;
    const char* env_path = std::getenv("ANNC_V2_GRAPH_REWRITER_PATH");
    if (env_path != nullptr && env_path[0] != '\0') {
      so_path = env_path;
    } else {
      Dl_info info;
      if (dladdr(reinterpret_cast<void*>(&AnncOptimizerLibraryAnchor),
                 &info)) {
        std::string self_dir(info.dli_fname);
        auto pos = self_dir.rfind('/');
        if (pos != std::string::npos) {
          so_path = self_dir.substr(0, pos + 1) + "libannc_graph_rewriter.so";
        }
      }
    }
    if (so_path.empty()) {
      so_path = "libannc_graph_rewriter.so";
    }
    resolved = true;
    handle = dlopen(so_path.c_str(), RTLD_NOW | RTLD_GLOBAL);
    if (handle == nullptr) {
      *error = "dlopen " + so_path + ": " + dlerror();
      resolved = false;
      return false;
    }
    rewrite = reinterpret_cast<AnncRewriteFn>(
        dlsym(handle, kAnncRewriteEntryName));
    if (rewrite == nullptr) {
      *error = std::string("dlsym ") + kAnncRewriteEntryName + ": " +
               dlerror();
      resolved = false;
      return false;
    }
    LOG(INFO) << "ANNCOptimizer loaded graph rewriter plugin: " << so_path;
  }
  const char* metadata = std::getenv("ANNC_V2_FUSION_METADATA");
  if (metadata == nullptr) {
    *error = "ANNC_V2_FUSION_METADATA is not set";
    return false;
  }
  const char* plugin_error = nullptr;
  bool ok = rewrite(graph, metadata, std::getenv("ANNC_V2_SHARED_LIB"),
                    std::getenv("ANNC_V2_ATIR_MODULE"),
                    std::getenv("ANNC_V2_KERNEL_NAME"), 0, &plugin_error);
  if (!ok) {
    *error = plugin_error != nullptr ? plugin_error : "rewrite failed";
  }
  return ok;
}

}  // namespace

Status ANNCOptimizer::Init(
    const tensorflow::RewriterConfig_CustomGraphOptimizer* config) {
  enabled_ = true;
  keep_temp_files_ = false;
  annc_verbose_ = false;
  timeout_seconds_ = kDefaultTimeoutSeconds;
  temp_dir_ = kDefaultTempDir;
  pipeline_path_ = kDefaultPipelinePath;
  annc_work_dir_.clear();

  if (GetEnvFlag(kEnvEnable)) {
    enabled_ = true;
  }

  const std::string env_pipeline = GetEnvStr(kEnvPipelinePath);
  if (!env_pipeline.empty()) {
    pipeline_path_ = env_pipeline;
  }

  const std::string env_work = GetEnvStr(kEnvWorkDir);
  if (!env_work.empty()) {
    annc_work_dir_ = env_work;
  }

  if (GetEnvFlag(kEnvVerbose)) {
    annc_verbose_ = true;
  }

  int env_timeout = GetEnvInt(kEnvTimeout);
  if (env_timeout > 0) {
    timeout_seconds_ = env_timeout;
  }

  if (GetEnvFlag(kEnvKeepTemps)) {
    keep_temp_files_ = true;
  } else {
    const char* env_keep = getenv(kEnvKeepTemps);
    if (env_keep && (env_keep[0] == '0' || env_keep[0] == 'f' || env_keep[0] == 'F')) {
      keep_temp_files_ = false;
    }
  }

  const std::string env_backend = GetEnvStr(kEnvBackend);
  if (!env_backend.empty()) {
    backend_ = env_backend;
  }

  if (config != nullptr) {
    for (const auto& param : config->parameter_map()) {
      const std::string& name = param.first;
      const std::string& value = param.second.s();

      if (name == "pipeline_path" || name == "annc_pipeline_path") {
        pipeline_path_ = value;
      } else if (name == "work_dir" || name == "annc_work_dir") {
        annc_work_dir_ = value;
      } else if (name == "temp_dir") {
        temp_dir_ = value;
      } else if (name == "timeout_seconds") {
        timeout_seconds_ = std::stoi(value);
      } else if (name == "keep_temp_files") {
        keep_temp_files_ = (value == "true" || value == "1");
      } else if (name == "annc_verbose" || name == "verbose") {
        annc_verbose_ = (value == "true" || value == "1");
      } else if (name == "enabled") {
        enabled_ = (value == "true" || value == "1");
      } else if (name == "batch_size") {
        batch_size_ = std::stoll(value);
      } else if (name == "backend") {
        backend_ = value;
      }
    }
  }

  LoadFusedOpLibrary();

  LOG(INFO) << "ANNCOptimizer initialized: "
            << "pipeline_path=" << pipeline_path_
            << ", temp_dir=" << temp_dir_
            << ", annc_work_dir=" << annc_work_dir_
            << ", timeout=" << timeout_seconds_ << "s"
            << ", enabled=" << enabled_
            << ", keep_temp_files=" << keep_temp_files_
            << ", annc_verbose=" << annc_verbose_
            << ", batch_size=" << batch_size_
            << ", backend=" << (backend_.empty() ? "generic" : backend_);

  return OkStatus();
}

void ANNCOptimizer::LoadFusedOpLibrary() {
  static bool loaded = false;
  if (loaded) return;

  const char* env_path = getenv(kEnvFusedOpPath);
  std::string so_path;
  if (env_path && env_path[0]) {
    so_path = env_path;
  } else {
    Dl_info info;
    if (dladdr(reinterpret_cast<void*>(&AnncOptimizerLibraryAnchor), &info)) {
      std::string self_dir(info.dli_fname);
      auto pos = self_dir.rfind('/');
      if (pos != std::string::npos) {
        so_path = self_dir.substr(0, pos + 1) + "libannc_fused_op.so";
      }
    }
  }

  if (so_path.empty()) {
    so_path = "libannc_fused_op.so";
  }

  void* handle = dlopen(so_path.c_str(), RTLD_NOW | RTLD_GLOBAL);
  if (handle) {
    LOG(INFO) << "ANNCOptimizer loaded fused op library: " << so_path;
    loaded = true;
  } else {
    LOG(WARNING) << "ANNCOptimizer could not load fused op library: "
                 << so_path << ": " << dlerror();
  }
}

Status ANNCOptimizer::Optimize(Cluster* cluster,
                                  const GrapplerItem& grappler_item,
                                  GraphDef* output) {
  (void)cluster;

  if (!enabled_) {
    LOG(INFO) << "ANNCOptimizer is disabled, skipping optimization";
    *output = grappler_item.graph;
    return OkStatus();
  }

  LOG(INFO) << "Running ANNCOptimizer on graph: " << grappler_item.id;

  for (const std::string& fetch : grappler_item.fetch) {
    if (IsRestoreFetch(fetch)) {
      LOG(INFO) << "ANNCOptimizer skipping restore graph fetch: " << fetch;
      *output = grappler_item.graph;
      return OkStatus();
    }
  }

  if (ContainsAnncFusedNode(grappler_item.graph)) {
    LOG(INFO) << "ANNCOptimizer skipping graph that already contains ANNCFused";
    *output = grappler_item.graph;
    return OkStatus();
  }

  // v2 in-process rewrite (opt-in): the PRELOAD plugin rewrites the graph
  // inside this process; on any failure fall back to the v1 pipeline path.
  if (V2InprocRewriteEnabled()) {
    GraphDef rewritten = grappler_item.graph;
    std::string v2_error;
    if (V2RewriteGraphInPlace(&rewritten, &v2_error)) {
      LOG(INFO) << "ANNCOptimizer v2 in-process rewrite applied";
      *output = std::move(rewritten);
      return OkStatus();
    }
    LOG(WARNING) << "v2 in-process rewrite failed: " << v2_error
                 << ", falling back to the v1 pipeline path";
  }

  GraphDef input_graph = grappler_item.graph;

  LOG(INFO) << "Input graph has " << input_graph.node_size() << " nodes";

  std::string input_graphdef_file = GenerateTempFilename("annc_input_graph_");
  std::string output_graphdef_file = GenerateTempFilename(kOutputPrefix);

  auto cleanup_temps = [&]() {
    if (!keep_temp_files_) {
      CleanupTempFiles({input_graphdef_file, output_graphdef_file});
    }
  };

  Status write_status = WriteGraphDefToFile(input_graph, &input_graphdef_file);
  if (!write_status.ok()) {
    LOG(WARNING) << "Failed to write input GraphDef: " << write_status.message();
    cleanup_temps();
    *output = grappler_item.graph;
    return OkStatus();
  }

  Status status =
      InvokePipeline(input_graphdef_file, output_graphdef_file,
                     grappler_item.id, grappler_item.fetch);
  if (!status.ok()) {
    LOG(WARNING) << "annc-tf-pipeline graph rewrite failed: " << status.message()
                 << ", returning original graph";
    *output = grappler_item.graph;
    cleanup_temps();
    return OkStatus();
  }

  status = ReadGraphDefFromFile(output_graphdef_file, output);
  if (!status.ok()) {
    LOG(WARNING) << "Failed to read rewritten GraphDef from annc-tf-pipeline: "
                 << status.message() << ", returning original graph";
    *output = grappler_item.graph;
  } else {
    for (int i = 0; i < output->node_size(); ++i) {
      auto* node = output->mutable_node(i);
      if (node->device().empty()) {
        node->set_device("/job:localhost/replica:0/task:0/device:CPU:0");
      }
    }
    LOG(INFO) << "ANNCOptimizer graph rewrite completed successfully, "
              << "node count: " << output->node_size();
  }

  cleanup_temps();
  return OkStatus();
}

Status ANNCOptimizer::WriteGraphDefToFile(const GraphDef& graph_def,
                                             std::string* filepath) {
  std::string graph_def_str;
  if (!graph_def.SerializeToString(&graph_def_str)) {
    return errors::Internal("Failed to serialize GraphDef");
  }

  int fd = open(filepath->c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
  if (fd < 0) {
    return errors::Internal(absl::StrCat("Failed to open file for writing: ",
                            *filepath, ": ", strerror(errno)));
  }

  ssize_t written = write(fd, graph_def_str.data(), graph_def_str.size());
  close(fd);

  if (written != static_cast<ssize_t>(graph_def_str.size())) {
    return errors::Internal(absl::StrCat("Failed to write GraphDef to file: ",
                            *filepath));
  }

  LOG(INFO) << "Wrote GraphDef to file: " << *filepath
            << " (size: " << graph_def_str.size() << " bytes)";

  return OkStatus();
}

Status ANNCOptimizer::ReadGraphDefFromFile(const std::string& filepath,
                                              GraphDef* graph_def) {
  std::string graph_def_str;

  int fd = open(filepath.c_str(), O_RDONLY);
  if (fd < 0) {
    return errors::Internal(absl::StrCat("Failed to open file for reading: ",
                            filepath, ": ", strerror(errno)));
  }

  const size_t kBufSize = 4096;
  char buf[kBufSize];
  ssize_t n;
  while ((n = read(fd, buf, kBufSize)) > 0) {
    graph_def_str.append(buf, n);
  }
  close(fd);

  if (n < 0) {
    return errors::Internal(absl::StrCat("Failed to read GraphDef from file: ",
                            filepath));
  }

  if (!graph_def->ParseFromString(graph_def_str)) {
    return errors::Internal(absl::StrCat("Failed to parse GraphDef from file: ", filepath));
  }

  LOG(INFO) << "Read GraphDef from file: " << filepath
            << " (size: " << graph_def_str.size() << " bytes)";

  return OkStatus();
}

std::string ANNCOptimizer::BuildPipelineWorkDir(
    const std::string& graph_id) const {
  if (!keep_temp_files_ && annc_work_dir_.empty()) return "";

  static std::atomic<uint64_t> invocation_counter{0};
  uint64_t ordinal = invocation_counter.fetch_add(1, std::memory_order_relaxed);
  auto now = std::chrono::steady_clock::now().time_since_epoch().count();

  std::string base = annc_work_dir_;
  if (base.empty()) {
    base = absl::StrCat(temp_dir_, "/", kDefaultWorkRoot);
  }
  while (!base.empty() && base.back() == '/') base.pop_back();

  return absl::StrCat(base, "/", SanitizePathComponent(graph_id), "_", now,
                      "_", ordinal);
}

Status ANNCOptimizer::InvokePipeline(const std::string& input_file,
                                     const std::string& output_file,
                                     const std::string& graph_id,
                                     const std::vector<std::string>& output_tensors) {
  const std::string pipeline_work_dir = BuildPipelineWorkDir(graph_id);
  LOG(INFO) << "Invoking annc-tf-pipeline graph rewrite: " << pipeline_path_
            << " with input=" << input_file
            << ", output=" << output_file
            << ", work_dir="
            << (pipeline_work_dir.empty() ? "<pipeline-default>"
                                          : pipeline_work_dir);

  // Any change here must be mirrored in the other three TensorFlow launch
  // sites:
  //   addons/tensorflow/plugin/optimizer.cc
  //   addons/tensorflow/support/jit_compiler.cc
  //   tensorflow_addons/annc_fused_op_jit.cc
  //   tensorflow_addons/annc_optimizer.cc
  // Build arguments and the sanitized environment in the parent. A fork child
  // of the multithreaded TensorFlow host must not allocate or mutate environ.
  std::vector<char*> argv;
  argv.push_back(const_cast<char*>(pipeline_path_.c_str()));
  argv.push_back(const_cast<char*>("--input_graphdef"));
  argv.push_back(const_cast<char*>(input_file.c_str()));
  argv.push_back(const_cast<char*>("--output_graphdef"));
  argv.push_back(const_cast<char*>(output_file.c_str()));
  if (!pipeline_work_dir.empty()) {
    argv.push_back(const_cast<char*>("--work_dir"));
    argv.push_back(const_cast<char*>(pipeline_work_dir.c_str()));
  }
  if (keep_temp_files_ || !pipeline_work_dir.empty()) {
    argv.push_back(const_cast<char*>("--keep_temps"));
  }
  if (annc_verbose_) {
    argv.push_back(const_cast<char*>("--verbose"));
  }
  std::string batch_size_str;
  if (batch_size_ > 0) {
    batch_size_str = std::to_string(batch_size_);
    argv.push_back(const_cast<char*>("--batch_size"));
    argv.push_back(const_cast<char*>(batch_size_str.c_str()));
  }
  if (!backend_.empty()) {
    argv.push_back(const_cast<char*>("--backend"));
    argv.push_back(const_cast<char*>(backend_.c_str()));
  }
  for (const std::string& tensor : output_tensors) {
    argv.push_back(const_cast<char*>("--output_tensor"));
    argv.push_back(const_cast<char*>(tensor.c_str()));
  }
  argv.push_back(nullptr);

  std::vector<char*> envp;
  for (char** env = environ; env && *env; ++env) {
    if (std::strncmp(*env, "LD_PRELOAD=", 11) != 0) envp.push_back(*env);
  }
  envp.push_back(nullptr);

  int dev_null_fd = -1;
  if (!annc_verbose_) {
    dev_null_fd = open("/dev/null", O_RDWR | O_CLOEXEC);
    if (dev_null_fd >= 0 && dev_null_fd <= STDERR_FILENO) {
      // Keep the source descriptor above stdout/stderr so addclose cannot
      // undo either redirection when the parent had closed standard streams.
      const int moved_fd =
          fcntl(dev_null_fd, F_DUPFD_CLOEXEC, STDERR_FILENO + 1);
      const int move_error = errno;
      close(dev_null_fd);
      dev_null_fd = moved_fd;
      errno = move_error;
    }
    if (dev_null_fd < 0) {
      LOG(WARNING) << "Cannot open /dev/null for annc-tf-pipeline output: "
                   << strerror(errno) << "; keeping inherited output streams";
    }
  }

  posix_spawn_file_actions_t file_actions;
  int spawn_error = posix_spawn_file_actions_init(&file_actions);
  if (spawn_error != 0) {
    if (dev_null_fd >= 0) close(dev_null_fd);
    return errors::Internal(absl::StrCat("Failed to initialize process spawn: ",
                            strerror(spawn_error)));
  }
  if (dev_null_fd >= 0) {
    spawn_error = posix_spawn_file_actions_adddup2(&file_actions, dev_null_fd,
                                                   STDOUT_FILENO);
    if (spawn_error == 0) {
      spawn_error = posix_spawn_file_actions_adddup2(&file_actions, dev_null_fd,
                                                     STDERR_FILENO);
    }
    if (spawn_error == 0) {
      spawn_error =
          posix_spawn_file_actions_addclose(&file_actions, dev_null_fd);
    }
  }

  pid_t pid = -1;
  if (spawn_error == 0) {
    spawn_error = posix_spawn(&pid, pipeline_path_.c_str(), &file_actions,
                              nullptr, argv.data(), envp.data());
  }
  posix_spawn_file_actions_destroy(&file_actions);
  if (dev_null_fd >= 0) close(dev_null_fd);
  if (spawn_error != 0) {
    return errors::Internal(absl::StrCat("Failed to spawn annc-tf-pipeline: ",
                            strerror(spawn_error)));
  }
  return WaitForProcess(pid, "annc-tf-pipeline");
}

Status ANNCOptimizer::WaitForProcess(pid_t pid, const std::string& process_name) {
  int status;
  pid_t ret;

  auto start = std::chrono::steady_clock::now();

  while ((ret = waitpid(pid, &status, WNOHANG)) == 0) {
    auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::steady_clock::now() - start).count();
    if (elapsed > timeout_seconds_) {
      kill(pid, SIGKILL);
      waitpid(pid, &status, 0);
      return errors::Internal(absl::StrCat(process_name,
                              " timed out after ", timeout_seconds_, "s"));
    }
    usleep(100000);
  }

  if (ret < 0) {
    return errors::Internal(absl::StrCat("waitpid failed for ", process_name,
                            ": ", strerror(errno)));
  }

  if (WIFEXITED(status) && WEXITSTATUS(status) == 0) {
    return OkStatus();
  }

  int exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
  return errors::Internal(absl::StrCat(process_name,
                          " process exited with code: ", exit_code));
}

std::string ANNCOptimizer::GenerateTempFilename(const std::string& prefix) {
  static std::mt19937 rng(std::random_device{}());
  std::uniform_int_distribution<uint64_t> dist;
  uint64_t rand_val = dist(rng);
  auto now = std::chrono::steady_clock::now().time_since_epoch().count();
  return absl::StrCat(temp_dir_, "/", prefix, now, "_", rand_val, ".pb");
}

void ANNCOptimizer::CleanupTempFile(const std::string& filepath) {
  if (unlink(filepath.c_str()) != 0 && errno != ENOENT) {
    LOG(WARNING) << "Failed to delete temp file: " << filepath
                 << ", error: " << strerror(errno);
  } else {
    LOG(INFO) << "Deleted temp file: " << filepath;
  }
}

void ANNCOptimizer::CleanupTempFiles(const std::vector<std::string>& filepaths) {
  for (const auto& filepath : filepaths) {
    CleanupTempFile(filepath);
  }
}

}  // namespace grappler
}  // namespace tensorflow
