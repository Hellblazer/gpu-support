package com.hellblazer.luciferase.gpu.test.opencl;

import com.hellblazer.luciferase.gpu.test.CICompatibleGPUTest;
import com.hellblazer.luciferase.gpu.test.MockPlatform;
import org.junit.jupiter.api.Test;
import org.lwjgl.system.MemoryStack;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeFalse;
import static org.lwjgl.opencl.CL10.*;

/**
 * compileProgram on a real device with kernel sources that are longer in UTF-8 bytes than in chars.
 * Skipped where there is no OpenCL, and also wherever {@code CI}, {@code GITHUB_ACTIONS} or another variable
 * MockPlatform looks for is set. What is handed to OpenCL is checked everywhere by ProgramSourceTest in the
 * resource module.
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

    @Test
    void releasesTheProgramWhenReadingTheBuildLogThrows() {
        try (var stack = MemoryStack.stackPush()) {
            long context = createContext(stack, firstPlatformAndDevice());
            int before = referenceCount(stack, context);
            var whileLive = new int[1];
            var refused = new IllegalStateException("thrown by the test");

            var thrown = assertThrows(IllegalStateException.class,
                () -> ESVODataStructures.BufferUtils.compileProgram(context, "__kernel void broken( {",
                    (program, device) -> {
                        whileLive[0] = referenceCount(stack, context);
                        throw refused;
                    }));

            assertSame(refused, thrown);
            assertTrue(whileLive[0] > before, "a live program is not counted");
            assertEquals(before, referenceCount(stack, context), "the failed program was not released");
            checkCLError(clReleaseContext(context));
        }
    }

    @Test
    void reportsALargeBuildLogAndReleasesTheProgram() {
        var broken = ("#warning " + "x".repeat(200) + "\n").repeat(800) + "__kernel void broken( {\n";
        try (var stack = MemoryStack.stackPush()) {
            var errcode = stack.mallocInt(1);
            long context = createContext(stack, firstPlatformAndDevice());
            int before = referenceCount(stack, context);
            // a program holds a reference to its context, so the count shows whether one was left behind
            long program = ESVODataStructures.BufferUtils.compileProgram(context,
                "__kernel void fine(__global int* v) { v[0] = 1; }\n");
            assertTrue(referenceCount(stack, context) > before, "a live program is not counted");
            checkCLError(clReleaseProgram(program));

            var failure = assertThrows(RuntimeException.class,
                                       () -> ESVODataStructures.BufferUtils.compileProgram(context, broken));

            assertTrue(failure.getMessage().startsWith("Program compilation failed:"), failure.getMessage());
            assertTrue(failure.getMessage().length() > 64 * 1024, "log of " + failure.getMessage().length());
            assertFalse(failure.getMessage().contains("\0"), "message holds the terminator");
            assertEquals(before, referenceCount(stack, context), "the failed program was not released");
            checkCLError(clReleaseContext(context));
        }
    }

    private static int referenceCount(MemoryStack stack, long context) {
        var count = stack.mallocInt(1);
        checkCLError(clGetContextInfo(context, CL_CONTEXT_REFERENCE_COUNT, count, null));
        return count.get(0);
    }

    private record PlatformAndDevice(long platform, long device) {}

    private PlatformAndDevice firstPlatformAndDevice() {
        var platform = discoverPlatforms().get(0);
        assumeFalse(MockPlatform.isMockPlatform(platform), "no real OpenCL platform");
        var devices = discoverDevices(platform.platformId(), CL_DEVICE_TYPE_ALL);
        assumeFalse(devices.isEmpty(), "no OpenCL device");
        assertFalse(devices.get(0).name().contains("\0"), "device name holds the terminator");
        return new PlatformAndDevice(platform.platformId(), devices.get(0).deviceId());
    }

    private static long createContext(MemoryStack stack, PlatformAndDevice on) {
        var errcode = stack.mallocInt(1);
        var properties = stack.pointers(CL_CONTEXT_PLATFORM, on.platform(), 0);
        long context = clCreateContext(properties, on.device(), null, 0, errcode);
        checkCLError(errcode.get(0));
        return context;
    }

    private void assertDoubles(String source) {
        var on = firstPlatformAndDevice();
        long device = on.device();

        try (var stack = MemoryStack.stackPush()) {
            var errcode = stack.mallocInt(1);
            long context = createContext(stack, on);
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
