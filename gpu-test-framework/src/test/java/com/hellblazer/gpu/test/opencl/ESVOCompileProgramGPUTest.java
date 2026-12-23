package com.hellblazer.luciferase.gpu.test.opencl;

import com.hellblazer.luciferase.gpu.test.CICompatibleGPUTest;
import com.hellblazer.luciferase.gpu.test.MockPlatform;
import org.junit.jupiter.api.Test;
import org.lwjgl.system.MemoryStack;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assumptions.assumeFalse;
import static org.lwjgl.opencl.CL10.*;

/**
 * compileProgram on a real device with kernel sources that are longer in UTF-8 bytes than in chars.
 * Skipped where there is no OpenCL; {@link ESVOProgramSourceTest} covers the hand-over everywhere.
 */
class ESVOCompileProgramGPUTest extends CICompatibleGPUTest {

    @Test
    void compilesAndRunsWithNonAsciiInAComment() {
        assertDoubles("""
            // x \u2192 2\u00b7x (\u00b5, \u0394, \u2211, \u2264)
            __kernel void twice(__global int* v) { v[get_global_id(0)] *= 2; }
            """);
    }

    /**
     * A short length can only cut the comment here, but it may cut inside a character. Apple's runtime
     * then finds the source is not UTF-8 and aborts the JVM.
     */
    @Test
    void compilesAndRunsWithNonAsciiAfterTheLastBrace() {
        assertDoubles("""
            __kernel void twice(__global int* v) { v[get_global_id(0)] *= 2; }
            // done: \u2211 \u2192 \u2264 \ud835\udd4f
            """);
    }

    private void assertDoubles(String source) {
        var platform = discoverPlatforms().get(0);
        assumeFalse(MockPlatform.isMockPlatform(platform), "no real OpenCL platform");
        var devices = discoverDevices(platform.platformId(), CL_DEVICE_TYPE_ALL);
        assumeFalse(devices.isEmpty(), "no OpenCL device");
        long device = devices.get(0).deviceId();

        try (var stack = MemoryStack.stackPush()) {
            var errcode = stack.mallocInt(1);
            var properties = stack.pointers(CL_CONTEXT_PLATFORM, platform.platformId(), 0);
            long context = clCreateContext(properties, device, null, 0, errcode);
            checkCLError(errcode.get(0));
            long queue = clCreateCommandQueue(context, device, 0, errcode);
            checkCLError(errcode.get(0));

            long program = ESVODataStructures.BufferUtils.compileProgram(context, source);
            long kernel = clCreateKernel(program, "twice", errcode);
            checkCLError(errcode.get(0));

            var values = stack.ints(1, 2, 3, 4);
            long memory = clCreateBuffer(context, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, values, errcode);
            checkCLError(errcode.get(0));
            checkCLError(clSetKernelArg1p(kernel, 0, memory));
            checkCLError(clEnqueueNDRangeKernel(queue, kernel, 1, null, stack.pointers(4), null, null, null));
            var result = stack.mallocInt(4);
            checkCLError(clEnqueueReadBuffer(queue, memory, true, 0, result, null, null));

            var actual = new int[4];
            result.get(actual);
            assertArrayEquals(new int[] { 2, 4, 6, 8 }, actual);

            clReleaseMemObject(memory);
            clReleaseKernel(kernel);
            clReleaseProgram(program);
            clReleaseCommandQueue(queue);
            clReleaseContext(context);
        }
    }
}
