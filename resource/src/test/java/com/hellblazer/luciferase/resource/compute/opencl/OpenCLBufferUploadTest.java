package com.hellblazer.luciferase.resource.compute.opencl;

import org.junit.jupiter.api.Test;

import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;

/** Whose buffer it is when {@link OpenCLBuffer#createWithData} cannot fill it. Needs no OpenCL device. */
class OpenCLBufferUploadTest {

    private static final long HANDLE = 7L;

    private static final class FakeDriver implements OpenCLBuffer.Driver {
        private final List<String>     calls = new ArrayList<>();
        private       RuntimeException noWrite;

        @Override
        public long create(int flags, long sizeBytes) {
            calls.add("create " + sizeBytes);
            return HANDLE;
        }

        @Override
        public void write(long buffer, ByteBuffer data) {
            calls.add("write " + buffer + " " + data.remaining());
            if (noWrite != null) {
                throw noWrite;
            }
        }

        @Override
        public int release(long buffer) {
            calls.add("release " + buffer);
            return 0;
        }
    }

    private static final float[] DATA = { 1.0f, 2.0f };

    @Test
    void aFailedUploadReleasesTheBuffer() {
        var driver = new FakeDriver();
        driver.noWrite = new RuntimeException("OpenCL clEnqueueWriteBuffer failed with error code: -5");

        var failure = assertThrows(RuntimeException.class,
                                   () -> OpenCLBuffer.createWithData(DATA, OpenCLBuffer.BufferAccess.READ_ONLY, driver));

        assertSame(driver.noWrite, failure);
        assertEquals(List.of("create 8", "write 7 8", "release 7"), driver.calls);
    }

    @Test
    void aFilledBufferIsTheCallersToClose() {
        var driver = new FakeDriver();

        var buffer = OpenCLBuffer.createWithData(DATA, OpenCLBuffer.BufferAccess.READ_ONLY, driver);

        assertEquals(List.of("create 8", "write 7 8"), driver.calls);
        buffer.close();
        buffer.close();
        assertEquals(List.of("create 8", "write 7 8", "release 7"), driver.calls);
    }
}
