package com.hellblazer.luciferase.resource.compute.opencl;

import org.junit.jupiter.api.Test;

import java.util.Arrays;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.lwjgl.system.MemoryUtil.memFloatBuffer;

/**
 * What {@link OpenCLKernel#setFloat3Arg} hands to the driver (byte count, value and argument index), and that a refusal
 * is thrown. The kernel is built with a recording {@link OpenCLKernel.ArgSetter} in place of the driver call, so no
 * device is needed and the test runs in CI.
 */
class OpenCLKernelFloat3ArgTest {

    /** A float3 has the size of a float4 (OpenCL C, "Alignment of Types"), and a driver may refuse any other. */
    @Test
    void float3IsPassedAsSixteenBytesWithZeroPadding() {
        var calls = new int[1];
        var size = new long[1];
        var argIndex = new int[1];
        var passed = new float[4];
        Arrays.fill(passed, Float.NaN);
        var kernel = new OpenCLKernel("float3", (handle, index, sizeInBytes, address) -> {
            calls[0]++;
            argIndex[0] = index;
            size[0] = sizeInBytes;
            var count = (int) (sizeInBytes / Float.BYTES);
            memFloatBuffer(address, count).get(passed, 0, count);
            return 0;
        });

        assertDoesNotThrow(() -> kernel.setFloat3Arg(2, 1.5f, 2.5f, 3.5f));

        assertEquals(1, calls[0], "driver calls");
        assertEquals(16, size[0], "arg_size");
        assertArrayEquals(new float[] { 1.5f, 2.5f, 3.5f, 0f }, passed);
        assertEquals(2, argIndex[0]);
    }

    @Test
    void aRefusedFloat3Throws() {
        var kernel = new OpenCLKernel("float3", (handle, index, sizeInBytes, address) -> -51);

        var thrown = assertThrows(RuntimeException.class, () -> kernel.setFloat3Arg(2, 1.5f, 2.5f, 3.5f));

        assertTrue(thrown.getMessage().contains("float3 argument 2"), thrown.getMessage());
        assertTrue(thrown.getMessage().contains("-51"), thrown.getMessage());
    }
}
