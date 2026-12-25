package com.hellblazer.luciferase.resource.compute.opencl;

import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.DisabledIfEnvironmentVariable;
import org.lwjgl.PointerBuffer;
import org.lwjgl.opencl.CL10;
import org.lwjgl.system.MemoryStack;

import java.util.concurrent.atomic.AtomicInteger;

import static com.hellblazer.luciferase.resource.testing.DeviceRequirement.assumeDevice;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

/** The releases against a real driver: that they succeed, over and over, and leave the JVM standing. */
@DisabledIfEnvironmentVariable(named = "CI", matches = "true", disabledReason = "OpenCL not available in CI")
class OpenCLContextReleaseDeviceTest {

    private static final int ROUNDS = 200;

    @BeforeEach
    void requireOpenCL() {
        boolean available;
        try (var stack = MemoryStack.stackPush()) {
            var platforms = stack.mallocInt(1);
            available = CL10.clGetPlatformIDs((PointerBuffer) null, platforms) == CL10.CL_SUCCESS
            && platforms.get(0) > 0;
        } catch (Exception | LinkageError e) {
            available = false;
        }
        assumeDevice(available, "OpenCL not available");
    }

    /** The device's driver, except that no queue can be had. */
    private static final class NoQueue implements OpenCLContext.Driver {
        private final OpenCLContext.Driver real     = OpenCLContext.lwjglDriver();
        private final AtomicInteger        released = new AtomicInteger();

        @Override
        public long device() {
            return real.device();
        }

        @Override
        public long createContext(long device) {
            return real.createContext(device);
        }

        @Override
        public long createQueue(long context, long device, long properties) {
            throw new RuntimeException("no queue");
        }

        @Override
        public void releaseQueue(long queue) {
            real.releaseQueue(queue);
        }

        @Override
        public void releaseContext(long context) {
            real.releaseContext(context);
            released.incrementAndGet();
        }
    }

    @Test
    void aContextLeftWithoutAQueueIsReleased() {
        var driver = new NoQueue();
        var context = new OpenCLContext(driver);

        for (int i = 0; i < ROUNDS; i++) {
            var failure = assertThrows(RuntimeException.class, context::acquire);
            assertArrayEquals(new Throwable[0], failure.getCause().getSuppressed(), "a release failed");
        }

        assertEquals(ROUNDS, driver.released.get());
    }

    @Test
    void aQueueAndThenItsContextCanBeReleased() {
        var driver = OpenCLContext.lwjglDriver();
        var device = driver.device();

        for (int i = 0; i < ROUNDS; i++) {
            var context = driver.createContext(device);
            var queue = driver.createQueue(context, device, 0);
            driver.releaseQueue(queue); // each throws unless the driver says CL_SUCCESS
            driver.releaseContext(context);
        }

        var context = new OpenCLContext(driver);
        context.acquire(); // and the device still opens
        context.release();
    }
}
