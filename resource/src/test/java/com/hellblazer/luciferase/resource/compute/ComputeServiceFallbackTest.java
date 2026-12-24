package com.hellblazer.luciferase.resource.compute;

import ch.qos.logback.classic.Level;
import ch.qos.logback.classic.Logger;
import ch.qos.logback.classic.spi.ILoggingEvent;
import ch.qos.logback.core.read.ListAppender;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.slf4j.LoggerFactory;

import java.util.ArrayDeque;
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

    /** The one warning per operation is per kind of failure: a new kind is not hidden behind an old one. */
    @Test
    void aNewCauseIsWarnedToo() {
        var causes = new ArrayDeque<RuntimeException>(List.of(new IllegalStateException("first"),
                                                              new IllegalStateException("same kind"),
                                                              new UnsupportedOperationException("another"),
                                                              new UnsupportedOperationException("again")));
        var service = new ComputeService(GPUBackend.OPENCL, () -> true, name -> {
            throw causes.remove();
        });

        for (int i = 0; i < 4; i++) {
            service.vectorAdd(A, B);
        }

        assertEquals(List.of(IllegalStateException.class.getName(), UnsupportedOperationException.class.getName()),
                     warnings().stream().map(w -> w.getThrowableProxy().getClassName()).toList());
    }

    // ========== A service with no GPU, whatever this host has ==========

    private static ComputeService withoutGpu() {
        return new ComputeService(GPUBackend.CPU_FALLBACK, () -> false, name -> "");
    }

    @Test
    void testCPUFallback_VectorAdd() {
        var cpu = withoutGpu();

        float[] result = cpu.vectorAdd(new float[] { 1.0f, 2.0f, 3.0f }, new float[] { 4.0f, 5.0f, 6.0f });

        assertArrayEquals(new float[] { 5.0f, 7.0f, 9.0f }, result, 0.0001f);
        assertEquals(GPUBackend.CPU_FALLBACK, cpu.lastBackend());
    }

    @Test
    void testCPUFallback_Saxpy() {
        var cpu = withoutGpu();

        float[] result = cpu.saxpy(2.0f, new float[] { 1.0f, 2.0f, 3.0f }, new float[] { 10.0f, 20.0f, 30.0f });

        assertArrayEquals(new float[] { 12.0f, 24.0f, 36.0f }, result, 0.0001f);
        assertEquals(GPUBackend.CPU_FALLBACK, cpu.lastBackend());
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
