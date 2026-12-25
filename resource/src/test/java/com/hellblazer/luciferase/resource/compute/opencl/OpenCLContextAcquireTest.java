package com.hellblazer.luciferase.resource.compute.opencl;

import ch.qos.logback.classic.Level;
import ch.qos.logback.classic.Logger;
import ch.qos.logback.classic.spi.ILoggingEvent;
import ch.qos.logback.core.AppenderBase;
import ch.qos.logback.core.read.ListAppender;
import org.junit.jupiter.api.Test;
import org.slf4j.LoggerFactory;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** What {@link OpenCLContext#acquire} opens, counts and releases. Needs no OpenCL device. */
class OpenCLContextAcquireTest {

    private static final long DEVICE  = 1L;
    private static final long CONTEXT = 2L;
    private static final long QUEUE   = 3L;

    /** Records the calls, and fails where it is told to. */
    private static final class FakeDriver implements OpenCLContext.Driver {
        private final List<String>     calls          = new ArrayList<>();
        private       RuntimeException noDevice;
        private       RuntimeException noQueue;
        private       RuntimeException noContextRelease;
        private       Error            noLibrary;

        @Override
        public long device() {
            calls.add("device");
            if (noLibrary != null) {
                throw noLibrary;
            }
            var failure = noDevice;
            if (failure != null) {
                noDevice = null; // once
                throw failure;
            }
            return DEVICE;
        }

        @Override
        public long createContext(long device) {
            calls.add("createContext " + device);
            return CONTEXT;
        }

        @Override
        public long createQueue(long context, long device, long properties) {
            calls.add("createQueue " + properties);
            if (noQueue != null) {
                throw noQueue;
            }
            return QUEUE;
        }

        @Override
        public void releaseQueue(long queue) {
            calls.add("releaseQueue " + queue);
        }

        @Override
        public void releaseContext(long context) {
            calls.add("releaseContext " + context);
            if (noContextRelease != null) {
                throw noContextRelease;
            }
        }

        private long count(String prefix) {
            return calls.stream().filter(c -> c.startsWith(prefix)).count();
        }
    }

    private static FakeDriver failsOnce() {
        var driver = new FakeDriver();
        driver.noDevice = new RuntimeException("No OpenCL devices found");
        return driver;
    }

    @Test
    void aFailureReachesTheCallerAndIsNotCounted() {
        var driver = failsOnce();
        var noDevice = driver.noDevice;
        var context = new OpenCLContext(driver);

        var failure = assertThrows(RuntimeException.class, context::acquire);

        assertSame(noDevice, failure.getCause());
        assertEquals(0, context.getRefCount(), "a failed initialisation was counted");
        assertFalse(context.isInitialized());
    }

    @Test
    void theNextAcquireTriesAgain() {
        var driver = failsOnce();
        var context = new OpenCLContext(driver);
        assertThrows(RuntimeException.class, context::acquire);

        context.acquire();

        assertEquals(2, driver.count("device"), "not tried again");
        assertEquals(CONTEXT, context.getContext());
        assertEquals(QUEUE, context.getCommandQueue());
        assertEquals(DEVICE, context.getDevice());
        assertEquals(1, context.getRefCount());
    }

    @Test
    void anErrorIsNotCountedEither() {
        var driver = new FakeDriver();
        driver.noLibrary = new UnsatisfiedLinkError("no OpenCL library");
        var context = new OpenCLContext(driver);

        assertSame(driver.noLibrary, assertThrows(UnsatisfiedLinkError.class, context::acquire));

        assertEquals(0, context.getRefCount());
    }

    @Test
    void releaseAfterAFailedAcquireStaysAtZero() {
        var context = new OpenCLContext(failsOnce());
        assertThrows(RuntimeException.class, context::acquire);

        context.release();

        assertEquals(0, context.getRefCount());
        context.acquire();
        assertEquals(1, context.getRefCount(), "the stray release was held against the next holder");
    }

    /** release() closes nothing, so even an unpaired one leaves another holder's handles in place. */
    @Test
    void anUnpairedReleaseLeavesAHoldersContextOpen() {
        var context = new OpenCLContext(failsOnce());
        assertThrows(RuntimeException.class, context::acquire);
        context.acquire(); // the holder

        context.release(); // the caller whose acquire failed

        assertEquals(CONTEXT, context.getContext());
        context.release();
        assertEquals(0, context.getRefCount(), "went negative");
        assertEquals(CONTEXT, context.getContext());
    }

    @Test
    void aFailedQueueReleasesTheContext() {
        var driver = new FakeDriver();
        driver.noQueue = new RuntimeException("Failed to create OpenCL command queue: -6");
        var context = new OpenCLContext(driver);

        var failure = assertThrows(RuntimeException.class, context::acquire);

        assertSame(driver.noQueue, failure.getCause());
        assertEquals(2, driver.count("createQueue"), "out of order, then in order");
        assertEquals("releaseContext " + CONTEXT, driver.calls.get(driver.calls.size() - 1));
        assertEquals(1, driver.count("releaseContext"));
        assertEquals(0, driver.count("releaseQueue"), "no queue was opened");
    }

    @Test
    void everyFailedAttemptReleasesItsOwnContext() {
        var driver = new FakeDriver();
        driver.noQueue = new RuntimeException("no queue");
        var context = new OpenCLContext(driver);

        for (int i = 0; i < 3; i++) {
            assertThrows(RuntimeException.class, context::acquire);
        }

        assertEquals(3, driver.count("createContext"));
        assertEquals(3, driver.count("releaseContext"));
    }

    @Test
    void aReleaseThatFailsIsAttachedToTheFailure() {
        var driver = new FakeDriver();
        driver.noQueue = new RuntimeException("no queue");
        driver.noContextRelease = new RuntimeException("clReleaseContext returned -34");
        var context = new OpenCLContext(driver);

        var failure = assertThrows(RuntimeException.class, context::acquire);

        assertSame(driver.noQueue, failure.getCause(), "the release failure replaced the cause");
        assertArrayEquals(new Throwable[] { driver.noContextRelease }, driver.noQueue.getSuppressed());
    }

    @Test
    void releasesRunNewestFirstAndOneFailingDoesNotSkipTheRest() {
        var order = new ArrayList<String>();
        var opened = new ArrayDeque<Runnable>();
        var broken = new IllegalStateException("queue release failed");
        opened.push(() -> order.add("context"));
        opened.push(() -> {
            order.add("queue");
            throw broken;
        });
        var failure = new RuntimeException("the step after the queue");

        OpenCLContext.unwind(opened, failure);

        assertEquals(List.of("queue", "context"), order);
        assertArrayEquals(new Throwable[] { broken }, failure.getSuppressed());
    }

    /** A host with a platform and no usable device is asked again by every GPU call. */
    @Test
    void aRepeatedFailureIsAnErrorOnlyOnce() {
        var driver = new FakeDriver();
        driver.noQueue = new RuntimeException("Failed to create OpenCL command queue: -6");
        var context = new OpenCLContext(driver);

        var logged = capture(() -> {
            for (int i = 0; i < 3; i++) {
                assertThrows(RuntimeException.class, context::acquire);
            }
        });

        assertEquals(List.of(Level.ERROR, Level.DEBUG, Level.DEBUG),
                     logged.stream().filter(e -> e.getMessage().startsWith("OpenCL initialization"))
                           .map(ILoggingEvent::getLevel).toList());
        for (var event : logged) {
            if (event.getMessage().startsWith("OpenCL initialization")) {
                assertNotNull(event.getThrowableProxy(), "no exception with: " + event);
            }
        }
    }

    @Test
    void anotherFailureIsAnErrorAgain() {
        var driver = new FakeDriver();
        var context = new OpenCLContext(driver);

        var logged = capture(() -> {
            driver.noQueue = new RuntimeException("Failed to create OpenCL command queue: -6");
            assertThrows(RuntimeException.class, context::acquire);
            driver.noQueue = new RuntimeException("Failed to create OpenCL command queue: -5");
            assertThrows(RuntimeException.class, context::acquire);
        });

        assertEquals(2, logged.stream().filter(e -> e.getLevel() == Level.ERROR).count());
    }

    /**
     * {@code getRefCount()} takes no lock. The warning is logged from inside {@code release()}, so an appender sees
     * the count that another thread could read at that moment.
     */
    @Test
    void anUnpairedReleaseNeverShowsANegativeCount() {
        var unpaired = new OpenCLContext(new FakeDriver());
        var seen = new ArrayList<Integer>();
        var logger = (Logger) LoggerFactory.getLogger(OpenCLContext.class);
        var appender = new AppenderBase<ILoggingEvent>() {
            @Override
            protected void append(ILoggingEvent event) {
                if (event.getLevel() == Level.WARN) {
                    seen.add(unpaired.getRefCount());
                }
            }
        };
        appender.start();
        logger.addAppender(appender);
        try {
            unpaired.release();
        } finally {
            logger.detachAppender(appender);
        }

        assertEquals(List.of(0), seen);
    }

    private static List<ILoggingEvent> capture(Runnable work) {
        var logger = (Logger) LoggerFactory.getLogger(OpenCLContext.class);
        var appender = new ListAppender<ILoggingEvent>();
        var level = logger.getLevel();
        appender.start();
        logger.addAppender(appender);
        logger.setLevel(Level.DEBUG);
        try {
            work.run();
        } finally {
            logger.setLevel(level);
            logger.detachAppender(appender);
        }
        return appender.list;
    }

    @Test
    void acquiringAndReleasingOverAndOverOpensOnce() {
        var driver = new FakeDriver();
        var context = new OpenCLContext(driver);

        for (int i = 0; i < 1000; i++) {
            context.acquire();
            context.release();
        }

        assertEquals(1, driver.count("createContext"));
        assertEquals(1, driver.count("createQueue"));
        assertEquals(CONTEXT, context.getContext(), "the handles are kept for the next acquire");
    }

    @Test
    void aDisabledGpuIsSaidByNameAndNothingIsOpened() {
        for (var property : List.of("gpu.disable", "luciferase.gpu.disable", "art.gpu.disable")) {
            var driver = new FakeDriver();
            var context = new OpenCLContext(driver);
            var before = System.getProperty(property);
            System.setProperty(property, "true");
            try {
                var failure = assertThrows(OpenCLContext.DisabledException.class, context::acquire, property);

                assertTrue(failure.getMessage().endsWith(" " + property), failure.getMessage());
                assertEquals(0, context.getRefCount(), "a disabled acquire was counted");
                assertFalse(context.isInitialized());
                for (var getter : List.<Runnable>of(context::getContext, context::getCommandQueue,
                                                    context::getDevice)) {
                    assertThrows(OpenCLContext.DisabledException.class, getter::run);
                }
                assertEquals(List.of(), driver.calls, "OpenCL was touched");
            } finally {
                if (before == null) {
                    System.clearProperty(property);
                } else {
                    System.setProperty(property, before);
                }
            }
            context.acquire();
            assertEquals(1, context.getRefCount(), "enabled again after " + property);
        }
    }
}
