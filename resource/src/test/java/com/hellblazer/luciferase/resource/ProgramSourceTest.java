package com.hellblazer.luciferase.resource;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.function.Executable;
import org.lwjgl.PointerBuffer;
import org.lwjgl.system.MemoryUtil;

import java.nio.ByteBuffer;
import java.nio.IntBuffer;
import java.util.concurrent.atomic.AtomicInteger;

import static java.nio.charset.StandardCharsets.UTF_8;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

/**
 * What ProgramSource hands to OpenCL and OpenGL: the UTF-8 bytes, their count, and a NUL after them.
 * Needs no device.
 */
class ProgramSourceTest {

    @Test
    void countsBytesWithNonAsciiInAComment() {
        assertHandsOver("// x \u2192 2\u00b7x (\u00b5, \u0394, \u2211, \u2264)\nint x;\n");
    }

    @Test
    void countsBytesWithNonAsciiAfterTheLastBrace() {
        // the last one is a surrogate pair: 2 chars, 4 bytes
        assertHandsOver("void f() { }\n// done: \u2211 \u2192 \u2264 \ud835\udd4f\n");
    }

    @Test
    void handsOverASourceLargerThanTheLwjglStack() {
        assertHandsOver("// \u2211\n" + "// padding\n".repeat(20_000));
    }

    /** OpenCL reads a source of length 0 as NUL-terminated. */
    @Test
    void terminatesAnEmptySource() {
        assertHandsOver("");
    }

    @Test
    void replacesALoneLowSurrogate() {
        assertHandsOver("// \udc00 x\n", "// ? x\n");
    }

    @Test
    void keepsTheNewlineAfterALoneHighSurrogate() {
        assertHandsOver("// \ud800\nint x;\n", "// ?\nint x;\n");
    }

    @Test
    void acceptsATrailingLoneHighSurrogate() {
        assertHandsOver("int x; // \ud800", "int x; // ?");
    }

    @Test
    void freesItsBufferWhenTheCallFails() {
        var heap = new PoisonedHeap();

        assertRefused(() -> ProgramSource.createCLProgram(7L, "int x;", IntBuffer.allocate(1),
                                                          (context, strings, lengths, errcode) -> {
                                                              throw new IllegalStateException("refused");
                                                          }, heap.heap()));
        assertRefused(() -> ProgramSource.setGLShaderSource(7, "int x;", (shader, strings, lengths) -> {
            throw new IllegalStateException("refused");
        }, heap.heap()));

        assertEquals(0, heap.live.get(), "buffers not freed");
    }

    /** Apple's OpenCL stops at a NUL whatever length it is given: the build succeeds and the kernel is missing. */
    @Test
    void refusesASourceWithANulCharacter() {
        var heap = new PoisonedHeap();
        var source = "int x;\0int y;";

        var cl = assertThrows(IllegalArgumentException.class,
                              () -> ProgramSource.createCLProgram(7L, source, IntBuffer.allocate(1),
                                                                  (context, strings, lengths, errcode) -> 42L,
                                                                  heap.heap()));
        var gl = assertThrows(IllegalArgumentException.class,
                              () -> ProgramSource.setGLShaderSource(7, source, (shader, strings, lengths) -> {},
                                                                    heap.heap()));

        var message = "Program source has a NUL character at index 6, where a driver would stop reading";
        assertEquals(message, cl.getMessage());
        assertEquals(message, gl.getMessage());
        assertEquals(0, heap.live.get(), "buffers not freed");
    }

    private static void assertRefused(Executable call) {
        assertEquals("refused", assertThrows(IllegalStateException.class, call).getMessage());
    }

    private static void assertHandsOver(String source) {
        assertHandsOver(source, source);
    }

    private static void assertHandsOver(String source, String expected) {
        var heap = new PoisonedHeap();
        var cl = new byte[1][];
        var gl = new byte[1][];

        var program = ProgramSource.createCLProgram(7L, source, IntBuffer.allocate(1),
            (context, strings, lengths, errcode) -> {
                cl[0] = read(strings, (int) lengths.get(0));
                return 42L;
            }, heap.heap());
        ProgramSource.setGLShaderSource(7, source,
            (shader, strings, lengths) -> gl[0] = read(strings, lengths.get(0)), heap.heap());

        // one byte more than the length: the terminator
        var terminated = (expected + '\0').getBytes(UTF_8);
        assertEquals(42L, program);
        assertArrayEquals(terminated, cl[0], "OpenCL");
        assertArrayEquals(terminated, gl[0], "OpenGL");
        assertEquals(0, heap.live.get(), "buffers not freed");
    }

    private static byte[] read(PointerBuffer strings, int length) {
        var bytes = new byte[length + 1];
        MemoryUtil.memByteBuffer(strings.get(0), bytes.length).get(bytes);
        return bytes;
    }

    /** Buffers with something other than NUL after their end, counted until they are freed. */
    private static final class PoisonedHeap {
        private final AtomicInteger live = new AtomicInteger();

        ProgramSource.Heap heap() {
            return new ProgramSource.Heap(size -> {
                var buffer = MemoryUtil.memAlloc(size + 16);
                MemoryUtil.memSet(buffer, 0x7f);
                live.incrementAndGet();
                return buffer.limit(size);
            }, (ByteBuffer buffer) -> {
                live.decrementAndGet();
                MemoryUtil.memFree(buffer);
            });
        }
    }
}
