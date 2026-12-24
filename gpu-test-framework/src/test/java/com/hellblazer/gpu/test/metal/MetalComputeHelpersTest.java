package com.hellblazer.luciferase.gpu.test.metal;

import org.junit.jupiter.api.Test;
import org.lwjgl.bgfx.BGFX;
import org.lwjgl.system.MemoryUtil;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

/** The parts of MetalComputeTest that need no GPU. */
class MetalComputeHelpersTest {

    @Test
    void everyFloatReachesTheByteBuffer() {
        var floats = MemoryUtil.memAllocFloat(1024);
        try {
            for (int i = 0; i < floats.capacity(); i++) {
                floats.put(i, i);
            }

            var bytes = MetalComputeTest.bytesOf(floats);
            try {
                assertEquals(4096, bytes.remaining());
                assertEquals(1023f, bytes.getFloat(bytes.position() + 1023 * Float.BYTES));
                assertEquals(1024, floats.remaining(), "the floats were consumed");
            } finally {
                MemoryUtil.memFree(bytes);
            }
        } finally {
            MemoryUtil.memFree(floats);
        }
    }

    @Test
    void handleZeroIsValid() {
        assertEquals((short) 0, MetalComputeTest.requireValid((short) 0, "buffer"));
    }

    @Test
    void theInvalidHandleIsRefused() {
        var failure = assertThrows(IllegalStateException.class,
                                   () -> MetalComputeTest.requireValid(BGFX.BGFX_INVALID_HANDLE, "buffer"));
        assertEquals("bgfx returned no buffer", failure.getMessage());
    }
}
