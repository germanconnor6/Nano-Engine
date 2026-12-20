CC      := gcc
NVCC    := /usr/local/cuda/bin/nvcc
CFLAGS  := -std=c11 -O3 -Wall -Wextra -march=armv8.2-a+fp16+dotprod -D_GNU_SOURCE
NVFLAGS := -arch=sm_87 -O3 -Xcompiler "-Wall -O3"
LDFLAGS := -lpthread -lm
CUDA_INC := -I/usr/local/cuda/include
CUDA_LIB := -L/usr/local/cuda/lib64 -lcudart -lstdc++ -Wl,-rpath,/usr/local/cuda/lib64

.PHONY: all clean phase1 phase2 phase3

all: phase1 phase2 phase3

phase1: qwen4_packer test_loader
phase2: test_phase2
phase3: qwen4_cli

qwen4_packer: packer.c qwen4_config.h
	$(CC) $(CFLAGS) -o $@ packer.c $(LDFLAGS)

test_loader: test_loader.c loader.c qwen4_config.h loader.h
	$(CC) $(CFLAGS) $(CUDA_INC) -o $@ test_loader.c loader.c $(CUDA_LIB) $(LDFLAGS)

kernels.o: kernels.cu kernels.h qwen4_config.h
	$(NVCC) $(NVFLAGS) -c kernels.cu -o $@

test_phase2: test_phase2.c loader.c tokenizer.c kernels.o qwen4_config.h loader.h tokenizer.h kernels.h
	$(CC) $(CFLAGS) $(CUDA_INC) -o $@ test_phase2.c loader.c tokenizer.c kernels.o $(CUDA_LIB) $(LDFLAGS)

qwen4_cli: main.c http_server.c qwen4_model.c nvme_stream.c loader.c tokenizer.c kernels.o \
           qwen4_config.h http_server.h qwen4_model.h nvme_stream.h loader.h tokenizer.h kernels.h
	$(CC) $(CFLAGS) $(CUDA_INC) -o $@ main.c http_server.c qwen4_model.c nvme_stream.c loader.c tokenizer.c kernels.o $(CUDA_LIB) $(LDFLAGS)

clean:
	rm -f qwen4_packer test_loader test_phase2 qwen4_cli *.o
