package com.hellblazer.luciferase.resource;

import org.lwjgl.PointerBuffer;
import org.lwjgl.opencl.CL10;
import org.lwjgl.opengl.GL20;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;

import java.nio.ByteBuffer;
import java.nio.IntBuffer;
import java.nio.charset.StandardCharsets;
import java.util.function.Consumer;
import java.util.function.IntFunction;

/**
 * Hands the source of a program to OpenCL or OpenGL: its UTF-8 bytes, their count, and a NUL after them. Both
 * APIs take the length in bytes, and OpenCL reads a source of length 0 as NUL-terminated. A lone surrogate
 * becomes {@code ?}; LWJGL's own encoder, behind its {@code CharSequence} forms, writes invalid UTF-8 for one,
 * can swallow the character after it, and throws on a trailing one.
 *
 * <p>A source with a NUL character is refused with an {@link IllegalArgumentException}: Apple's OpenCL stops
 * reading there whatever length it is given, and builds what came before.
 */
public final class ProgramSource {

    @FunctionalInterface
    interface ClCall {
        long create(long context, PointerBuffer strings, PointerBuffer lengths, IntBuffer errcode);
    }

    @FunctionalInterface
    interface GlCall {
        void source(int shader, PointerBuffer strings, IntBuffer lengths);
    }

    record Heap(IntFunction<ByteBuffer> allocate, Consumer<ByteBuffer> free) {}

    private static final Heap HEAP = new Heap(MemoryUtil::memAlloc, MemoryUtil::memFree);

    private ProgramSource() {
    }

    /**
     * {@code clCreateProgramWithSource} for one source string.
     *
     * @param errcode receives the OpenCL error code
     * @return the program handle
     */
    public static long createCLProgram(long context, String source, IntBuffer errcode) {
        return createCLProgram(context, source, errcode, CL10::clCreateProgramWithSource, HEAP);
    }

    /** {@code glShaderSource} for one source string. */
    public static void setGLShaderSource(int shader, String source) {
        setGLShaderSource(shader, source, GL20::glShaderSource, HEAP);
    }

    static long createCLProgram(long context, String source, IntBuffer errcode, ClCall call, Heap heap) {
        var utf8 = encode(source, heap);
        try (var stack = MemoryStack.stackPush()) {
            return call.create(context, stack.pointers(utf8), stack.pointers(utf8.remaining()), errcode);
        } finally {
            heap.free().accept(utf8);
        }
    }

    static void setGLShaderSource(int shader, String source, GlCall call, Heap heap) {
        var utf8 = encode(source, heap);
        try (var stack = MemoryStack.stackPush()) {
            call.source(shader, stack.pointers(utf8), stack.ints(utf8.remaining()));
        } finally {
            heap.free().accept(utf8);
        }
    }

    private static ByteBuffer encode(String source, Heap heap) {
        int nul = source.indexOf('\0');
        if (nul >= 0) {
            throw new IllegalArgumentException("Program source has a NUL character at index " + nul
            + ", where a driver would stop reading");
        }
        var bytes = source.getBytes(StandardCharsets.UTF_8);
        var utf8 = heap.allocate().apply(bytes.length + 1);
        utf8.put(bytes).put((byte) 0).flip();
        // the terminator stays past the limit, so remaining() is the length
        return utf8.limit(bytes.length);
    }
}
