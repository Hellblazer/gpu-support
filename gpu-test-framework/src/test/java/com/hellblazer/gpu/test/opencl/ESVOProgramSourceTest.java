package com.hellblazer.luciferase.gpu.test.opencl;

import org.junit.jupiter.api.Test;
import org.lwjgl.system.MemoryUtil;

import java.util.concurrent.atomic.AtomicReference;

import static java.nio.charset.StandardCharsets.UTF_8;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * What compileProgram hands to OpenCL. The length is a byte count, so it must be that of the UTF-8
 * source and not the number of chars in the String. Needs no OpenCL device.
 */
class ESVOProgramSourceTest {

    @Test
    void handsOverTheWholeSourceWithNonAsciiInAComment() {
        assertWholeSourceHandedOver("""
            // x \u2192 2\u00b7x (\u00b5, \u0394, \u2211, \u2264)
            __kernel void twice(__global int* v) { v[get_global_id(0)] *= 2; }
            """);
    }

    @Test
    void handsOverTheWholeSourceWithNonAsciiAfterTheLastBrace() {
        // the last one is a surrogate pair: 2 chars, 4 bytes
        assertWholeSourceHandedOver("""
            __kernel void twice(__global int* v) { v[get_global_id(0)] *= 2; }
            // done: \u2211 \u2192 \u2264 \ud835\udd4f
            """);
    }

    @Test
    void handsOverASourceLargerThanTheLwjglStack() {
        assertWholeSourceHandedOver("// \u2211\n" + "// padding\n".repeat(20_000));
    }

    private static void assertWholeSourceHandedOver(String source) {
        assertTrue(source.getBytes(UTF_8).length > source.length(), "source must have multi-byte characters");
        var handedOver = new AtomicReference<String>();

        var program = ESVODataStructures.BufferUtils.createProgram(7L, source, new int[1],
            (context, strings, lengths, errcode) -> {
                var bytes = new byte[(int) lengths.get(0)];
                MemoryUtil.memByteBuffer(strings.get(0), bytes.length).get(bytes);
                handedOver.set(new String(bytes, UTF_8));
                return 42L;
            });

        assertEquals(42L, program);
        assertEquals(source, handedOver.get());
    }
}
