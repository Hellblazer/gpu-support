package com.hellblazer.luciferase.resource.compute.opencl;

import org.junit.jupiter.api.Test;

import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.Supplier;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;

/** What {@link OpenCLContext#acquire} counts when initialisation fails. Needs no OpenCL device. */
class OpenCLContextAcquireTest {

    private static final OpenCLContext.Handles HANDLES = new OpenCLContext.Handles(1L, 2L, 3L, true);

    private final RuntimeException noDevice = new RuntimeException("No OpenCL devices found");
    private final AtomicInteger    attempts = new AtomicInteger();

    /** Fails the first time it is asked, and opens after that. */
    private final Supplier<OpenCLContext.Handles> failsOnce = () -> {
        if (attempts.incrementAndGet() == 1) {
            throw noDevice;
        }
        return HANDLES;
    };

    @Test
    void aFailureReachesTheCallerAndIsNotCounted() {
        var context = new OpenCLContext(failsOnce);

        var failure = assertThrows(RuntimeException.class, context::acquire);

        assertSame(noDevice, failure.getCause());
        assertEquals(0, context.getRefCount(), "a failed initialisation was counted");
        assertFalse(context.isInitialized());
    }

    @Test
    void theNextAcquireTriesAgain() {
        var context = new OpenCLContext(failsOnce);
        assertThrows(RuntimeException.class, context::acquire);

        context.acquire();

        assertEquals(2, attempts.get(), "not tried again");
        assertEquals(2L, context.getContext());
        assertEquals(3L, context.getCommandQueue());
        assertEquals(1L, context.getDevice());
        assertEquals(1, context.getRefCount());
    }

    @Test
    void anErrorIsNotCountedEither() {
        var missing = new UnsatisfiedLinkError("no OpenCL library");
        var context = new OpenCLContext(() -> {
            throw missing;
        });

        assertSame(missing, assertThrows(UnsatisfiedLinkError.class, context::acquire));

        assertEquals(0, context.getRefCount());
    }

    @Test
    void releaseAfterAFailedAcquireStaysAtZero() {
        var context = new OpenCLContext(failsOnce);
        assertThrows(RuntimeException.class, context::acquire);

        context.release();

        assertEquals(0, context.getRefCount());
        context.acquire();
        assertEquals(1, context.getRefCount(), "the stray release was held against the next holder");
    }

    /** release() closes nothing, so even an unpaired one leaves another holder's handles in place. */
    @Test
    void anUnpairedReleaseLeavesAHoldersContextOpen() {
        var context = new OpenCLContext(failsOnce);
        assertThrows(RuntimeException.class, context::acquire);
        context.acquire(); // the holder

        context.release(); // the caller whose acquire failed

        assertEquals(2L, context.getContext());
        context.release();
        assertEquals(0, context.getRefCount(), "went negative");
        assertEquals(2L, context.getContext());
    }
}
