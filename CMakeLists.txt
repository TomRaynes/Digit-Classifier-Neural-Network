cmake_minimum_required(VERSION 3.29)
project(neural_network C)

set(CMAKE_C_STANDARD 99)

add_executable(train_cnn
        nn.h
        cnn.h
        training_data.c
        train_cnn.c
        tensor.c
        layers.c
        cnn.c
        augment.c)
