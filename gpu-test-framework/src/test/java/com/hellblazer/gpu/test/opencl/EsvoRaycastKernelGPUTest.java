package com.hellblazer.luciferase.gpu.test.opencl;

import com.hellblazer.luciferase.gpu.test.CICompatibleGPUTest;
import com.hellblazer.luciferase.gpu.test.KernelResourceLoader;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.DisabledIfEnvironmentVariable;
import org.lwjgl.PointerBuffer;
import org.lwjgl.system.MemoryStack;

import java.nio.ByteBuffer;

import static com.hellblazer.luciferase.resource.testing.DeviceRequirement.assumeDevice;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.lwjgl.opencl.CL10.*;
import static org.lwjgl.system.MemoryUtil.memAlloc;
import static org.lwjgl.system.MemoryUtil.memCalloc;
import static org.lwjgl.system.MemoryUtil.memFree;

/**
 * {@code kernels/esvo_raycast.cl} on a device: it builds, and a hit lies within the ray's tMin and tMax. The
 * offsets below are the kernel's own struct layouts, with float3 sixteen bytes wide; they are not those of
 * {@link ESVODataStructures}, apart from the node.
 */
@DisabledIfEnvironmentVariable(named = "CI", matches = "true", disabledReason = "OpenCL not available in CI")
class EsvoRaycastKernelGPUTest extends CICompatibleGPUTest {

    private static final int RAY    = 48; // origin 0, direction 16, tMin 32, tMax 36
    private static final int RESULT = 48; // hit 0, t 4, normal 16, voxelValue 32
    private static final int PARAMS = 64; // maxDepth 0, maxIterations 4, epsilon 8, rootSize 12, rootOrigin 16

    /** The box [0,1]^3, seen from x = -2 along x: entered at t = 2, left at t = 3. */
    private static final float[][] LIMITS = { { 0.0f, 100.0f }, // whole
                                              { 0.0f, 1.5f },   // tMax short of the box
                                              { 3.5f, 100.0f }, // tMin past the box
                                              { 2.5f, 100.0f } }; // starts inside it

    @Test
    void theRayKernelHitsOnlyBetweenTMinAndTMax() {
        var results = run("esvo_raycast", RESULT);
        try {
            var hits = new int[LIMITS.length];
            for (int i = 0; i < LIMITS.length; i++) {
                hits[i] = results.getInt(i * RESULT);
            }
            assertArrayEquals(new int[] { 1, 0, 0, 1 }, hits);
            assertEquals(2.0f, results.getFloat(4), 1e-4f);
            assertEquals(2.5f, results.getFloat(3 * RESULT + 4), 1e-4f);
            assertEquals(7, results.getInt(32), "the leaf's attributes");
        } finally {
            memFree(results);
        }
    }

    @Test
    void theShadowKernelIsOccludedOnlyBetweenTMinAndTMax() {
        var visibility = run("esvo_shadow_ray", Integer.BYTES);
        try {
            var actual = new int[LIMITS.length];
            for (int i = 0; i < LIMITS.length; i++) {
                actual[i] = visibility.getInt(i * Integer.BYTES);
            }
            assertArrayEquals(new int[] { 0, 1, 1, 0 }, actual);
        } finally {
            memFree(visibility);
        }
    }

    /** Runs one kernel over the rays of {@link #LIMITS} against a single leaf node; the caller frees the output. */
    private ByteBuffer run(String entryPoint, int bytesPerRay) {
        var platform = realPlatforms().get(0).platformId();
        var devices = discoverDevices(platform, CL_DEVICE_TYPE_ALL);
        assumeDevice(!devices.isEmpty(), "no OpenCL device");
        long device = devices.get(0).deviceId();

        ByteBuffer node = new ESVODataStructures.OctreeNode() {{ attributes = 7; }}.toBuffer();
        ByteBuffer nodes = memAlloc(node.remaining()).put(node).flip();
        ByteBuffer rays = memCalloc(LIMITS.length * RAY);
        for (int i = 0; i < LIMITS.length; i++) {
            rays.putFloat(i * RAY, -2.0f).putFloat(i * RAY + 4, 0.5f).putFloat(i * RAY + 8, 0.5f);
            rays.putFloat(i * RAY + 16, 1.0f);
            rays.putFloat(i * RAY + 32, LIMITS[i][0]).putFloat(i * RAY + 36, LIMITS[i][1]);
        }
        ByteBuffer params = memCalloc(PARAMS);
        params.putInt(0, 4).putInt(4, 64).putFloat(8, 1e-6f).putFloat(12, 1.0f);
        ByteBuffer output = memCalloc(LIMITS.length * bytesPerRay);

        try (var stack = MemoryStack.stackPush()) {
            var error = stack.mallocInt(1);
            long context = clCreateContext((PointerBuffer) null, device, null, 0, error);
            checkCLError(error.get(0));
            long queue = clCreateCommandQueue(context, device, 0, error);
            checkCLError(error.get(0));
            long program = ESVODataStructures.BufferUtils.compileProgram(
            context, KernelResourceLoader.loadKernel("kernels/esvo_raycast.cl"));
            long kernel = clCreateKernel(program, entryPoint, error);
            checkCLError(error.get(0));

            var memory = new long[] { buffer(context, nodes, error), buffer(context, rays, error),
                                      buffer(context, output, error), buffer(context, params, error) };
            for (int i = 0; i < memory.length; i++) {
                checkCLError(clSetKernelArg1p(kernel, i, memory[i]));
            }
            checkCLError(clSetKernelArg1i(kernel, memory.length, LIMITS.length));
            checkCLError(clEnqueueNDRangeKernel(queue, kernel, 1, null, stack.pointers(LIMITS.length), null, null,
                                                null));
            checkCLError(clEnqueueReadBuffer(queue, memory[2], true, 0, output, null, null));

            for (var mem : memory) {
                clReleaseMemObject(mem);
            }
            clReleaseKernel(kernel);
            clReleaseProgram(program);
            clReleaseCommandQueue(queue);
            clReleaseContext(context);
        } finally {
            memFree(nodes);
            memFree(rays);
            memFree(params);
        }
        return output;
    }

    private static long buffer(long context, ByteBuffer contents, java.nio.IntBuffer error) {
        long memory = clCreateBuffer(context, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, contents, error);
        checkCLError(error.get(0));
        return memory;
    }
}
