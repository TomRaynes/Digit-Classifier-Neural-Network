cmake_minimum_required(VERSION 3.29)
project(neural_network C)

set(CMAKE_C_STANDARD 99)

# Optimise aggressively for the host CPU; training is compute-bound.
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_C_FLAGS_RELEASE "-O3 -funroll-loops")

add_executable(train_cnn
        nn.h
        cnn.h
        training_data.c
        train_cnn.c
        tensor.c
        layers.c
        cnn.c
        augment.c)

add_executable(serve
        nn.h
        cnn.h
        serve.c
        tensor.c
        layers.c
        cnn.c)
