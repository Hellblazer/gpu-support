package com.hellblazer.luciferase.resource.compute.opencl;

import org.junit.jupiter.api.Test;

import java.util.Arrays;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.lwjgl.system.MemoryUtil.memFloatBuffer;

/**
 * What {@link OpenCLKernel#setFloat3Arg} hands to the driver. The driver call is replaced, so no device is needed and
 * the test runs in CI.
 */
class OpenCLKernelFloat3ArgTest {

    /** A float3 has the size of a float4 (OpenCL C, "Alignment of Types"), and a driver may refuse any other. */
    @Test
    void float3IsPassedAsSixteenBytesWithZeroPadding() {
        var size = new long[1];
        var passed = new float[4];
        Arrays.fill(passed, Float.NaN);
        var target = new long[2];

        var status = OpenCLKernel.setFloat3((kernel, index, sizeInBytes, address) -> {
            target[0] = kernel;
            target[1] = index;
            size[0] = sizeInBytes;
            var count = (int) (sizeInBytes / Float.BYTES);
            memFloatBuffer(address, count).get(passed, 0, count);
            return -51;
        }, 7L, 2, 1.5f, 2.5f, 3.5f);

        assertEquals(16, size[0], "arg_size");
        assertArrayEquals(new float[] { 1.5f, 2.5f, 3.5f, 0f }, passed);
        assertArrayEquals(new long[] { 7, 2 }, target);
        assertEquals(-51, status, "the driver's status is returned");
    }
}
