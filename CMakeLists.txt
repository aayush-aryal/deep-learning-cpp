cmake_minimum_required(VERSION 3.10)
project(deep-learning-cpp)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED True)

include_directories(include)
add_executable(run_engine 
                main.cpp 
                src/Tensor.cpp
                src/autograd/ops/AddBackward.cpp
                src/autograd/ops/MatmulBackward.cpp
                src/autograd/ops/ReluBackward.cpp
                src/autograd/ops/MSEBackward.cpp
                src/autograd/ops/Softmax.cpp
                src/autograd/ops/ExpBackward.cpp 
                src/autograd/ops/LogBackward.cpp
                src/autograd/ops/NegateBackward.cpp 
                src/autograd/ops/ReciprocalBackward.cpp 
                src/autograd/ops/SqrtBackward.cpp
                src/autograd/ops/MultiplyBackward.cpp
                src/autograd/ops/AxisSumBackward.cpp
                src/autograd/ops/PermuteBackward.cpp
                src/autograd/ops/ReshapeBackward.cpp
                src/autograd/ops/GatherBackward.cpp
                src/SGD.cpp
                src/nn/Linear.cpp
                src/nn/Relu.cpp
                src/nn/Sequential.cpp
                src/nn/MultiHeadAttention.cpp
                src/nn/LayerNorm.cpp
                src/nn/Embedding.cpp
                src/nn/PositionalEncoding.cpp
                src/nn/FeedForwardBlock.cpp
                src/nn/TransformerBlock.cpp
                src/nn/TransformerLM.cpp
                src/Generate.cpp
                src/Adam.cpp
                src/Dataloader.cpp
                src/Tokenizer.cpp
                src/TextDataset.cpp
                src/utility.cpp
                src/Checkpoint.cpp
                src/capi.cpp
                )


find_package(Doxygen)

if(DOXYGEN_FOUND)
    add_custom_target(docs
        COMMAND ${DOXYGEN_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/Doxyfile
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        COMMENT "Generating documentation with Doxygen"
        VERBATIM
    )
endif()

add_library(dl_capi STATIC 
src/capi.cpp 
src/Tensor.cpp 
src/autograd/ops/AddBackward.cpp 
src/autograd/ops/MatmulBackward.cpp
src/autograd/ops/ReluBackward.cpp
    src/autograd/ops/MSEBackward.cpp
    src/autograd/ops/Softmax.cpp
    src/autograd/ops/ExpBackward.cpp
    src/autograd/ops/LogBackward.cpp
    src/autograd/ops/NegateBackward.cpp
    src/autograd/ops/ReciprocalBackward.cpp
    src/autograd/ops/SqrtBackward.cpp
    src/autograd/ops/MultiplyBackward.cpp
    src/autograd/ops/AxisSumBackward.cpp
    src/autograd/ops/PermuteBackward.cpp
    src/autograd/ops/ReshapeBackward.cpp
    src/autograd/ops/GatherBackward.cpp
    src/SGD.cpp
    src/nn/Linear.cpp
    src/nn/Relu.cpp
    src/nn/Sequential.cpp
    src/nn/MultiHeadAttention.cpp
    src/nn/LayerNorm.cpp
    src/nn/Embedding.cpp
    src/nn/PositionalEncoding.cpp
    src/nn/FeedForwardBlock.cpp
    src/nn/TransformerBlock.cpp
    src/nn/TransformerLM.cpp
    src/Adam.cpp
    src/Dataloader.cpp
    src/Tokenizer.cpp
    src/TextDataset.cpp
    src/Checkpoint.cpp
    src/Generate.cpp
    src/utility.cpp
)
target_include_directories(dl_capi PUBLIC include)
target_compile_options(dl_capi PRIVATE -fno-sanitize=address)
target_link_options(dl_capi PRIVATE -fno-sanitize=address)
