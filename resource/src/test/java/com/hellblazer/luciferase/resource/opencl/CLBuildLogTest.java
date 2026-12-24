package com.hellblazer.luciferase.resource.opencl;

import org.junit.jupiter.api.Test;
import org.lwjgl.opencl.CL10;
import org.lwjgl.system.MemoryUtil;

import java.nio.ByteBuffer;
import java.util.Arrays;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.Consumer;
import java.util.function.IntFunction;

import static java.nio.charset.StandardCharsets.UTF_8;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

/** How CLBuildLog sizes and decodes what OpenCL gives it. Needs no OpenCL device. */
class CLBuildLogTest {

    @Test
    void readsALogLargerThanTheLwjglStack() {
        var log = "warning: \u2211 is not ASCII\n".repeat(20_000);

        assertEquals(log, CLBuildLog.read(holding(log + '\0')));
    }

    @Test
    void leavesOutTheTerminator() {
        assertEquals("error", CLBuildLog.read(holding("error\0")));
    }

    /** A log of one byte is only the terminator: nothing to allocate or read. */
    @Test
    void isEmptyWhenThereIsNoLog() {
        IntFunction<ByteBuffer> noAllocation = size -> {
            throw new AssertionError("allocated " + size + " bytes for an empty log");
        };
        for (var stored : new String[] { "\0", "" }) {
            assertEquals("", CLBuildLog.read(holding(stored), noAllocation, MemoryUtil::memFree));
        }
    }

    @Test
    void failsWhenOpenCLRefusesTheSizeQuery() {
        var failure = assertThrows(RuntimeException.class, () -> CLBuildLog.read((value, sizeReturn) -> {
            if (sizeReturn != null) {
                sizeReturn.put(0, 0);
            }
            return CL10.CL_INVALID_DEVICE;
        }));
        assertEquals("OpenCL error: " + CL10.CL_INVALID_DEVICE, failure.getMessage());
    }

    @Test
    void failsWhenOpenCLRefusesTheLogQuery() {
        var failure = assertThrows(RuntimeException.class, () -> CLBuildLog.read((value, sizeReturn) -> {
            if (value == null) {
                sizeReturn.put(0, 6);
                return CL10.CL_SUCCESS;
            }
            return CL10.CL_INVALID_PROGRAM;
        }));
        assertEquals("OpenCL error: " + CL10.CL_INVALID_PROGRAM, failure.getMessage());
    }

    @Test
    void freesItsBufferWhetherOrNotTheQuerySucceeds() {
        var live = new AtomicInteger();
        IntFunction<ByteBuffer> allocate = size -> {
            live.incrementAndGet();
            return MemoryUtil.memAlloc(size);
        };
        Consumer<ByteBuffer> free = buffer -> {
            live.decrementAndGet();
            MemoryUtil.memFree(buffer);
        };

        assertEquals("error", CLBuildLog.read(holding("error\0"), allocate, free));
        var failure = assertThrows(RuntimeException.class, () -> CLBuildLog.read((value, sizeReturn) -> {
            if (sizeReturn != null) {
                sizeReturn.put(0, 6);
                return CL10.CL_SUCCESS;
            }
            return CL10.CL_INVALID_DEVICE;
        }, allocate, free));
        assertEquals("OpenCL error: " + CL10.CL_INVALID_DEVICE, failure.getMessage());

        assertEquals(0, live.get(), "buffers not freed");
    }

    /** A driver whose log is exactly these bytes. */
    private static CLBuildLog.Query holding(String stored) {
        var bytes = stored.getBytes(UTF_8);
        return (value, sizeReturn) -> {
            if (sizeReturn != null) {
                sizeReturn.put(0, bytes.length);
            }
            if (value != null) {
                if (value.remaining() < bytes.length) {
                    return CL10.CL_INVALID_VALUE;
                }
                value.duplicate().put(Arrays.copyOf(bytes, bytes.length));
            }
            return CL10.CL_SUCCESS;
        };
    }
}
