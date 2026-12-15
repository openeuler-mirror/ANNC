#ifndef ANNC_DRIVER_OPTIONS_H
#define ANNC_DRIVER_OPTIONS_H

// Option model and argv interpretation of the annc driver.
//
// Kept out of annc.cpp so the argument contract can be exercised without an
// LLVM/MLIR toolchain: tests/integration/annc_driver compiles a probe that
// includes this header and drives parseArgs directly. Nothing here may depend
// on MLIR, so the header stays free of LLVM includes.

#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

// Kernel library directory: ANNC_KERNEL_LIB_PATH when set, otherwise the
// install-time default compiled into the driver. Defined in annc.cpp.
std::string getKernelLibPath();

class CompilationConfig {
public:
    std::string inputFile;
    std::string outputFile;
    std::string testFile;
    std::string programDir;
    std::string packedRhsC;
    std::string kernelLibPath;
    bool verbose = false;
    bool sharedLibrary = false;
    std::vector<std::string> extraArgs;
    std::vector<std::string> linkObjects;
    std::string mLirSymbolName = "annc";  // step4.o_mlirannc
    int M = 0, K = 0, N = 0;  // .mlir

    CompilationConfig() = default;

    void parseArgs(int argc, char **argv) {
        programDir = std::filesystem::path(argv[0]).parent_path().string();
        for (int i = 1; i < argc; i++) {
            const std::string arg = argv[i];
            // A value-taking option needs its value: a missing or empty token,
            // or another option in that position (`-o --shared`), used to be
            // consumed silently, so the output kept its default name or became
            // the option spelling itself.
            auto value = [&](const char *option) -> std::string {
                if (i + 1 >= argc || argv[i + 1][0] == '\0' ||
                    argv[i + 1][0] == '-')
                    throw std::runtime_error(std::string(option) +
                                             " requires a value");
                return argv[++i];
            };
            if (arg == "-v" || arg == "--verbose") {
                verbose = true;
            } else if (arg == "-o") {
                outputFile = value(arg.c_str());
            } else if (arg == "-t" || arg == "--test") {
                testFile = value(arg.c_str());
            } else if (arg == "--kernel-lib-path") {
                kernelLibPath = value(arg.c_str());
            } else if (arg == "--packed-rhs-c") {
                packedRhsC = value(arg.c_str());
            } else if (arg == "--shared" || arg == "-shared") {
                sharedLibrary = true;
            } else if (arg.size() > 1 && arg[0] == '-' && arg[1] != '-') {
                // Unknown single-dash options used to fall through to the
                // positional slot and turn into the input file.
                throw std::runtime_error("unknown option: " + arg);
            } else if (arg.find("--") == 0) {
                extraArgs.push_back(arg);
            } else if (inputFile.empty()) {
                inputFile = arg;
            }
        }

        if (inputFile.empty()) {
            throw std::runtime_error("Input file not specified");
        }

        if (kernelLibPath.empty()) {
            kernelLibPath = getKernelLibPath();
        }
        if (!std::filesystem::is_directory(kernelLibPath)) {
            throw std::runtime_error("Kernel library directory does not exist: " +
                                     kernelLibPath);
        }

        if (outputFile.empty()) {
            if (sharedLibrary) {
                outputFile = std::filesystem::path(inputFile).stem().string() +
                             ".so";
            } else {
                outputFile = std::filesystem::path(inputFile).stem().string() +
                             ".out";
            }
        }

        if (testFile.empty()) {
            testFile = "test.c";
        }
    }
};

#endif  // ANNC_DRIVER_OPTIONS_H
