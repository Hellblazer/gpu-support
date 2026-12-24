package com.hellblazer.luciferase.resource.compute;

import ch.qos.logback.classic.Level;
import ch.qos.logback.classic.Logger;
import ch.qos.logback.classic.spi.ILoggingEvent;
import ch.qos.logback.core.read.ListAppender;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.slf4j.LoggerFactory;

import java.util.List;
import java.util.concurrent.atomic.AtomicInteger;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;

/** What {@link ComputeService} says and logs when the GPU path fails. Needs no OpenCL device. */
class ComputeServiceFallbackTest {

    private static final float[] A = { 1.0f, 2.0f };
    private static final float[] B = { 3.0f, 4.0f };

    private final AtomicInteger             gpuAttempts = new AtomicInteger();
    private final ListAppender<ILoggingEvent> logged    = new ListAppender<>();
    private final Logger                    logger      = (Logger) LoggerFactory.getLogger(ComputeService.class);

    /** A service that believes it has a GPU and fails at the first thing it does for it. */
    private final ComputeService failing = new ComputeService(GPUBackend.OPENCL, () -> true, name -> {
        gpuAttempts.incrementAndGet();
        throw new IllegalStateException("no kernel " + name);
    });

    @BeforeEach
    void capture() {
        logged.start();
        logger.addAppender(logged);
    }

    @AfterEach
    void stop() {
        logger.detachAppender(logged);
    }

    private List<ILoggingEvent> warnings() {
        return logged.list.stream().filter(e -> e.getLevel() == Level.WARN).toList();
    }

    @Test
    void theFallbackComputesAndSaysItWasTheCpu() {
        assertNull(failing.lastBackend(), "nothing has run");

        assertArrayEquals(new float[] { 4.0f, 6.0f }, failing.vectorAdd(A, B));
        assertEquals(GPUBackend.CPU_FALLBACK, failing.lastBackend());
        assertArrayEquals(new float[] { 5.0f, 8.0f }, failing.saxpy(2.0f, A, B));
        assertEquals(GPUBackend.CPU_FALLBACK, failing.lastBackend());
        assertArrayEquals(new float[] { 2.0f, 4.0f }, failing.scale(A, 2.0f));
        assertEquals(GPUBackend.CPU_FALLBACK, failing.lastBackend());
        assertEquals(3, gpuAttempts.get(), "the GPU path was not tried");
    }

    @Test
    void withoutAGpuItSaysCpuToo() {
        var none = new ComputeService(GPUBackend.CPU_FALLBACK, () -> false, name -> "");

        none.vectorAdd(A, B);

        assertEquals(GPUBackend.CPU_FALLBACK, none.lastBackend());
        assertEquals(List.of(), warnings());
    }

    @Test
    void theCauseIsWarnedOncePerOperationWithItsException() {
        for (int i = 0; i < 3; i++) {
            failing.vectorAdd(A, B);
            failing.scale(A, 2.0f);
        }

        var warnings = warnings();
        assertEquals(2, warnings.size(), warnings.toString());
        for (var warning : warnings) {
            assertNotNull(warning.getThrowableProxy(), "no exception with: " + warning);
            assertEquals(IllegalStateException.class.getName(), warning.getThrowableProxy().getClassName());
        }
    }

    /** OpenCL has no zero-length buffer: trying would fail, and use up the one warning. */
    @Test
    void emptyInputIsNotAFailure() {
        var empty = new float[0];

        assertEquals(0, failing.vectorAdd(empty, empty).length);
        assertEquals(0, failing.saxpy(1.0f, empty, empty).length);
        assertEquals(0, failing.scale(empty, 1.0f).length);

        assertEquals(0, gpuAttempts.get(), "the GPU path was tried");
        assertEquals(List.of(), warnings());
        assertEquals(GPUBackend.CPU_FALLBACK, failing.lastBackend());
    }
}
