package com.hellblazer.luciferase.gpu.test.opencl;

import org.lwjgl.PointerBuffer;
import org.lwjgl.system.MemoryStack;

import java.nio.ByteBuffer;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.lwjgl.opencl.CL10.*;

/**
 * One OpenCL program built on one device, for the tests of {@code kernels/esvo_raycast.cl}.
 */
final class EsvoKernelProgram implements AutoCloseable {

    private final long context;
    private final long queue;
    private final long program;

    EsvoKernelProgram(long device, String source) {
        try (var stack = MemoryStack.stackPush()) {
            var error = stack.mallocInt(1);
            context = clCreateContext((PointerBuffer) null, device, null, 0, error);
            assertEquals(CL_SUCCESS, error.get(0), "clCreateContext");
            queue = clCreateCommandQueue(context, device, 0, error);
            assertEquals(CL_SUCCESS, error.get(0), "clCreateCommandQueue");
        }
        program = ESVODataStructures.BufferUtils.compileProgram(context, source);
    }

    /**
     * Runs a kernel whose arguments are the buffers in order, then {@code numRays} if it is not negative. Each
     * buffer is copied to the device and read back into the same {@link ByteBuffer}; positions stay where they are.
     */
    void run(String entryPoint, int globalSize, int numRays, ByteBuffer... buffers) {
        try (var stack = MemoryStack.stackPush()) {
            var error = stack.mallocInt(1);
            long kernel = clCreateKernel(program, entryPoint, error);
            assertEquals(CL_SUCCESS, error.get(0), "clCreateKernel " + entryPoint);
            var memory = new long[buffers.length];
            for (int i = 0; i < buffers.length; i++) {
                memory[i] = clCreateBuffer(context, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, buffers[i], error);
                assertEquals(CL_SUCCESS, error.get(0), "clCreateBuffer " + i);
                assertEquals(CL_SUCCESS, clSetKernelArg1p(kernel, i, memory[i]), "clSetKernelArg " + i);
            }
            if (numRays >= 0) {
                assertEquals(CL_SUCCESS, clSetKernelArg1i(kernel, buffers.length, numRays), "numRays");
            }
            assertEquals(CL_SUCCESS, clEnqueueNDRangeKernel(queue, kernel, 1, null, stack.pointers(globalSize), null,
                                                            null, null), "enqueue " + entryPoint);
            for (int i = 0; i < buffers.length; i++) {
                assertEquals(CL_SUCCESS, clEnqueueReadBuffer(queue, memory[i], true, 0, buffers[i], null, null),
                             "read " + i);
                clReleaseMemObject(memory[i]);
            }
            clReleaseKernel(kernel);
        }
    }

    @Override
    public void close() {
        clReleaseProgram(program);
        clReleaseCommandQueue(queue);
        clReleaseContext(context);
    }
}
