package com.hellblazer.luciferase.resource.opencl;

import org.lwjgl.PointerBuffer;
import org.lwjgl.opencl.CL10;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;

import java.nio.ByteBuffer;
import java.util.function.Consumer;
import java.util.function.IntFunction;

/**
 * Reads the build log of an OpenCL program, into the native heap: a log has no size limit and the LWJGL stack
 * does. CLProgramHandle reads its kernel names, the same kind of string, through the package-private form.
 */
public final class CLBuildLog {

    /** {@code clGetProgramBuildInfo(CL_PROGRAM_BUILD_LOG)} for one program and device; a test passes its own. */
    @FunctionalInterface
    interface Query {
        int get(ByteBuffer value, PointerBuffer sizeReturn);
    }

    private CLBuildLog() {
    }

    /**
     * @return the log without its terminator, empty if the program has none for this device
     * @throws RuntimeException if OpenCL refuses the query
     */
    public static String read(long program, long device) {
        return read((value, sizeReturn) -> CL10.clGetProgramBuildInfo(program, device, CL10.CL_PROGRAM_BUILD_LOG,
                                                                      value, sizeReturn));
    }

    static String read(Query query) {
        return read(query, MemoryUtil::memAlloc, MemoryUtil::memFree);
    }

    static String read(Query query, IntFunction<ByteBuffer> allocate, Consumer<ByteBuffer> free) {
        try (var stack = MemoryStack.stackPush()) {
            var size = stack.mallocPointer(1);
            check(query.get(null, size));
            int bytes = (int) size.get(0);
            if (bytes <= 1) {
                return "";
            }
            var log = allocate.apply(bytes);
            try {
                check(query.get(log, null));
                return MemoryUtil.memUTF8(log, bytes - 1);
            } finally {
                free.accept(log);
            }
        }
    }

    private static void check(int error) {
        if (error != CL10.CL_SUCCESS) {
            throw new RuntimeException("OpenCL error: " + error);
        }
    }
}
