cmake_minimum_required(VERSION 3.20)
project(annc_remote_call LANGUAGES CXX)

option(ANNC_ENABLE_GRPC "Build the gRPC transport and handshake" ON)
option(ANNC_LINK_PROTOBUF
       "Link an external Protobuf library; TF framework already carries one"
       ${ANNC_ENABLE_GRPC})

set(ANNC_TF_INCLUDE_DIR "" CACHE PATH "TensorFlow C++ include directory")
set(ANNC_TF_FRAMEWORK_LIB "" CACHE FILEPATH "libtensorflow_framework library")

find_package(Python3 COMPONENTS Interpreter REQUIRED)

if(NOT ANNC_TF_INCLUDE_DIR)
  execute_process(
    COMMAND ${Python3_EXECUTABLE} -c
            "import os, tensorflow; print(os.path.join(os.path.dirname(tensorflow.__file__), 'include'))"
    OUTPUT_VARIABLE ANNC_TF_INCLUDE_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_VARIABLE ANNC_TF_PROBE_ERROR)
  if(NOT ANNC_TF_INCLUDE_DIR)
    message(FATAL_ERROR "cannot locate TensorFlow headers: ${ANNC_TF_PROBE_ERROR}")
  endif()
endif()

if(NOT ANNC_TF_FRAMEWORK_LIB)
  execute_process(
    COMMAND ${Python3_EXECUTABLE} -c
            "import os, tensorflow; print(os.path.join(os.path.dirname(tensorflow.__file__), 'libtensorflow_framework.so.2'))"
    OUTPUT_VARIABLE ANNC_TF_FRAMEWORK_LIB
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_VARIABLE ANNC_TF_PROBE_ERROR)
  if(NOT ANNC_TF_FRAMEWORK_LIB)
    message(FATAL_ERROR "cannot locate libtensorflow_framework: ${ANNC_TF_PROBE_ERROR}")
  endif()
endif()

find_package(Protobuf QUIET)
if(ANNC_ENABLE_GRPC)
  if(NOT Protobuf_FOUND)
    message(FATAL_ERROR "gRPC builds require the Protobuf development package")
  endif()
  find_package(gRPC CONFIG REQUIRED)
endif()

find_program(ANNC_PROTOC_EXECUTABLE
             NAMES protoc
             DOC "protoc matching the TensorFlow protobuf headers")
if(NOT ANNC_PROTOC_EXECUTABLE)
  message(FATAL_ERROR "protoc is required to generate the wire protocol")
endif()
set(ANNC_PROTO_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../proto)
set(ANNC_PROTO_VENDOR_DIR ${ANNC_PROTO_DIR}/vendor)
set(ANNC_GEN_DIR ${CMAKE_CURRENT_BINARY_DIR}/gen)
file(MAKE_DIRECTORY ${ANNC_GEN_DIR})
set(ANNC_PROTO_SOURCE ${ANNC_PROTO_DIR}/annc_remote.proto)

set(ANNC_PROTO_OUTPUTS
    ${ANNC_GEN_DIR}/annc_remote.pb.cc
    ${ANNC_GEN_DIR}/annc_remote.pb.h)
if(ANNC_ENABLE_GRPC)
  list(APPEND ANNC_PROTO_OUTPUTS
       ${ANNC_GEN_DIR}/annc_remote.grpc.pb.cc
       ${ANNC_GEN_DIR}/annc_remote.grpc.pb.h)
  add_custom_command(
    OUTPUT ${ANNC_PROTO_OUTPUTS}
    COMMAND ${ANNC_PROTOC_EXECUTABLE}
            -I${ANNC_PROTO_DIR} -I${ANNC_PROTO_VENDOR_DIR}
            --cpp_out=${ANNC_GEN_DIR} --grpc_out=${ANNC_GEN_DIR}
            --plugin=protoc-gen-grpc=$<TARGET_FILE:gRPC::grpc_cpp_plugin>
            ${ANNC_PROTO_SOURCE}
    DEPENDS ${ANNC_PROTO_SOURCE}
            ${ANNC_PROTO_VENDOR_DIR}/tensorflow/core/framework/tensor.proto
    VERBATIM)
else()
  add_custom_command(
    OUTPUT ${ANNC_PROTO_OUTPUTS}
    COMMAND ${ANNC_PROTOC_EXECUTABLE}
            -I${ANNC_PROTO_DIR} -I${ANNC_PROTO_VENDOR_DIR}
            --cpp_out=${ANNC_GEN_DIR}
            ${ANNC_PROTO_SOURCE}
    DEPENDS ${ANNC_PROTO_SOURCE}
            ${ANNC_PROTO_VENDOR_DIR}/tensorflow/core/framework/tensor.proto
    VERBATIM)
endif()

set(ANNC_SOURCES
    remote_call_op.cc
    communication_runtime.cc
    runtime_c_api.cc
    ${ANNC_GEN_DIR}/annc_remote.pb.cc)

if(ANNC_ENABLE_GRPC)
  list(APPEND ANNC_SOURCES grpc_transport.cc
       ${ANNC_GEN_DIR}/annc_remote.grpc.pb.cc)
else()
  list(APPEND ANNC_SOURCES grpc_transport_stub.cc)
endif()

add_library(annc_remote_call SHARED ${ANNC_SOURCES})

target_include_directories(annc_remote_call PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../../..
    ${ANNC_GEN_DIR}
    ${ANNC_TF_INCLUDE_DIR})
if(Protobuf_FOUND)
  target_include_directories(annc_remote_call PRIVATE ${Protobuf_INCLUDE_DIRS})
endif()

target_compile_features(annc_remote_call PRIVATE cxx_std_17)
target_compile_definitions(annc_remote_call PRIVATE _GLIBCXX_USE_CXX11_ABI=1)

target_link_libraries(annc_remote_call PRIVATE ${ANNC_TF_FRAMEWORK_LIB})
if(ANNC_LINK_PROTOBUF AND Protobuf_FOUND)
  target_link_libraries(annc_remote_call PRIVATE Protobuf::libprotobuf)
endif()
if(ANNC_ENABLE_GRPC)
  target_link_libraries(annc_remote_call PRIVATE gRPC::grpc++)
endif()

get_filename_component(ANNC_TF_LIB_DIR ${ANNC_TF_FRAMEWORK_LIB} DIRECTORY)
set_target_properties(annc_remote_call PROPERTIES
    BUILD_RPATH ${ANNC_TF_LIB_DIR}
    INSTALL_RPATH ${ANNC_TF_LIB_DIR})
