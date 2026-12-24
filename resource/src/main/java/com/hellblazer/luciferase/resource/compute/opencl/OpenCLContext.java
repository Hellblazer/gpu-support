package com.hellblazer.luciferase.resource.compute.opencl;

import org.lwjgl.PointerBuffer;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.ArrayDeque;
import java.util.Deque;
import java.util.HashSet;
import java.util.Set;
import java.util.concurrent.atomic.AtomicInteger;

import static org.lwjgl.opencl.CL10.*;
import static org.lwjgl.system.MemoryStack.stackPush;

/**
 * Singleton OpenCL context manager.
 *
 * <p>Ensures only ONE OpenCL context and command queue exist per JVM,
 * preventing resource leaks and state corruption.
 *
 * <p>The command queue is created with CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE flag
 * when supported, which allows GPU drivers to automatically schedule kernels across
 * all GPU cores. This enables better hardware utilization without sacrificing
 * correctness, as OpenCL event dependencies ensure proper kernel ordering where needed.
 *
 * <p>Usage:
 * <pre>{@code
 * var ctx = OpenCLContext.getInstance();
 * ctx.acquire();
 * try {
 *     long context = ctx.getContext();
 *     long commandQueue = ctx.getCommandQueue();
 *     // Use OpenCL resources...
 * } finally {
 *     ctx.release();
 * }
 * }</pre>
 *
 * <h3>Test Isolation</h3>
 * <p>For test isolation, use {@link #testReset()} which resets internal state
 * without releasing OpenCL resources.
 * For true isolation, use JVM fork (Maven Surefire forkCount).
 *
 * @see com.hellblazer.luciferase.resource.compute.GPUBackend
 * @see com.hellblazer.luciferase.resource.compute.BackendSelector
 */
public class OpenCLContext {

    private static final Logger log = LoggerFactory.getLogger(OpenCLContext.class);
    private static final Object LOCK = new Object();
    private static volatile OpenCLContext INSTANCE;

    private long context = 0L;
    private long commandQueue = 0L;
    private long device = 0L;
    private final AtomicInteger refCount = new AtomicInteger(0);
    private volatile boolean initialized = false;
    private volatile boolean outOfOrderSupported = false;

    /** What initialisation opens. */
    record Handles(long device, long context, long commandQueue, boolean outOfOrder) {}

    /** The OpenCL calls that initialisation makes, and their undoing. A test passes its own. */
    interface Driver {
        /** The first platform's first GPU, or failing that its first CPU. */
        long device();

        long createContext(long device);

        long createQueue(long context, long device, long properties);

        void releaseQueue(long queue);

        void releaseContext(long context);
    }

    /** OpenCL was asked for while a system property disables it. */
    public static final class DisabledException extends IllegalStateException {
        DisabledException(String property) {
            super("OpenCL is disabled by the system property " + property);
        }
    }

    private final Driver driver;
    private final Set<String> failuresLogged = new HashSet<>(); // guarded by LOCK

    private OpenCLContext() {
        this(new LwjglDriver());
    }

    OpenCLContext(Driver driver) {
        this.driver = driver;
    }

    static Driver lwjglDriver() {
        return new LwjglDriver();
    }

    /**
     * Get the singleton instance.
     *
     * @return The singleton OpenCLContext instance
     */
    public static OpenCLContext getInstance() {
        if (INSTANCE == null) {
            synchronized (LOCK) {
                if (INSTANCE == null) {
                    INSTANCE = new OpenCLContext();
                }
            }
        }
        return INSTANCE;
    }

    /**
     * Acquire the OpenCL context (increment reference count).
     * Initializes OpenCL on first acquisition.
     *
     * <p>An acquire whose initialization fails is not counted, so there is nothing to release, and the next
     * acquire tries again. Whatever the failed attempt had opened is released before it throws.
     *
     * @throws DisabledException if a system property disables OpenCL before it has been initialized
     * @throws RuntimeException  if OpenCL initialization fails
     */
    public void acquire() {
        synchronized (LOCK) {
            if (refCount.get() == 0) {
                // First acquire - initialize OpenCL
                initialize();
            }
            refCount.incrementAndGet();
        }
    }

    /**
     * Release the OpenCL context (decrement reference count).
     *
     * <p>The last release closes nothing: there is one context and one queue for the life of the process,
     * and every later acquire uses them again, so acquiring and releasing repeatedly opens nothing new.
     * Kernels and buffers keep the raw handles and hold no reference of their own ({@code create()}
     * acquires only if the context is not yet initialised, and never releases), so the count does not say
     * whether the queue is in use, and closing here could pull the handles out from under their users.
     */
    public void release() {
        synchronized (LOCK) {
            // tested before the decrement: getRefCount() takes no lock and must not see -1
            if (refCount.get() == 0) {
                log.warn("OpenCL context released more times than acquired!");
                return;
            }
            int count = refCount.decrementAndGet();

            if (count == 0) {
                log.debug("OpenCL context reference count reached 0 - context remains active until JVM shutdown");
            }
        }
    }

    /**
     * Get the OpenCL context handle.
     *
     * @return The native OpenCL context pointer
     * @throws IllegalStateException if not initialized
     */
    public long getContext() {
        if (!initialized || context == 0L) {
            throw unavailable("OpenCL context");
        }
        return context;
    }

    /**
     * Get the OpenCL command queue handle.
     *
     * @return The native OpenCL command queue pointer
     * @throws IllegalStateException if not initialized
     */
    public long getCommandQueue() {
        if (!initialized || commandQueue == 0L) {
            throw unavailable("OpenCL command queue");
        }
        return commandQueue;
    }

    /**
     * Get the OpenCL device handle.
     *
     * @return The native OpenCL device pointer
     * @throws IllegalStateException if not initialized
     */
    public long getDevice() {
        if (!initialized || device == 0L) {
            throw unavailable("OpenCL device");
        }
        return device;
    }

    /**
     * Check if OpenCL is initialized.
     *
     * @return true if context, command queue, and device are all initialized
     */
    public boolean isInitialized() {
        return initialized && context != 0L && commandQueue != 0L;
    }

    /**
     * Get current reference count (for debugging).
     *
     * @return The current reference count
     */
    public int getRefCount() {
        return refCount.get();
    }

    /**
     * Check if out-of-order execution is supported on this device.
     *
     * @return true if command queue was created with CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE
     */
    public boolean isOutOfOrderSupported() {
        return outOfOrderSupported;
    }

    /**
     * Reset context state for testing. DOES NOT release OpenCL resources.
     *
     * <p><b>WARNING</b>: This method is for TESTING ONLY. It resets internal state
     * without releasing OpenCL resources: kernels and buffers keep the raw handles and hold no reference
     * of their own ({@code create()} acquires only if the context is not yet initialised, and never
     * releases), so the count does not say whether the queue is in use.
     * For true isolation, use separate JVM forks.
     *
     * <p>After calling this method:
     * <ul>
     *   <li>getInstance() returns a new instance</li>
     *   <li>The old context and queue are never released, one pair per reset that follows an initialisation</li>
     *   <li>Next acquire() will initialize a fresh context</li>
     * </ul>
     */
    public static void testReset() {
        synchronized (LOCK) {
            if (INSTANCE != null) {
                log.debug("testReset() called - resetting singleton state (resources leak intentionally)");
                INSTANCE = null;
            }
        }
    }

    private void initialize() {
        if (initialized) {
            log.debug("OpenCL already initialized");
            return;
        }

        var property = disabledBy();
        if (property != null) {
            throw new DisabledException(property);
        }

        // NOTE: We deliberately do NOT call CL.create() here.
        // CL.create() causes SIGSEGV crashes in Apple's GPU drivers when running
        // in forked JVM processes (like Maven Surefire). The OpenCL ICD loader
        // handles initialization automatically when we call clGetPlatformIDs,
        // and this approach is used by the existing gpu-test-framework tests.

        try {
            var handles = openDevice();
            device = handles.device();
            context = handles.context();
            commandQueue = handles.commandQueue();
            outOfOrderSupported = handles.outOfOrder();

            initialized = true;
            log.info("OpenCL context initialized successfully (refCount=1)");

        } catch (Exception e) {
            // every later acquire tries again: one error per cause, and the cause travels in the exception each time
            if (failuresLogged.add(e.toString())) {
                log.error("OpenCL initialization failed; the same failure again is logged at debug", e);
            } else {
                log.debug("OpenCL initialization failed again", e);
            }
            throw new RuntimeException("Failed to initialize OpenCL", e);
        }
    }

    /** @return the system property that disables OpenCL, or null */
    private static String disabledBy() {
        for (var property : new String[] { "gpu.disable", "luciferase.gpu.disable", "art.gpu.disable" }) {
            if (Boolean.getBoolean(property)) {
                if (property.startsWith("art.")) {
                    log.warn("art.gpu.disable is deprecated, use gpu.disable instead");
                }
                return property;
            }
        }
        return null;
    }

    /** Why there is no handle to give. */
    private static IllegalStateException unavailable(String what) {
        var property = disabledBy();
        return property != null ? new DisabledException(property)
                                : new IllegalStateException(what + " not initialized. Call acquire() first.");
    }

    private Handles openDevice() {
        var opened = new ArrayDeque<Runnable>();
        try {
            var device = driver.device();
            var context = driver.createContext(device);
            opened.push(() -> driver.releaseContext(context));

            // Out-of-order execution first (better performance on Apple GPUs)
            long commandQueue;
            var outOfOrder = true;
            try {
                commandQueue = driver.createQueue(context, device, CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE);
            } catch (RuntimeException refused) {
                log.debug("Out-of-order execution not supported, creating standard queue: {}", refused.getMessage());
                commandQueue = driver.createQueue(context, device, 0);
                outOfOrder = false;
            }
            // nothing below can fail today; registered so that a step added later releases it too
            var queue = commandQueue;
            opened.push(() -> driver.releaseQueue(queue));

            log.info("OpenCL command queue created, out-of-order execution {}", outOfOrder ? "on" : "off");
            return new Handles(device, context, commandQueue, outOfOrder);
        } catch (Throwable failure) {
            unwind(opened, failure);
            throw failure;
        }
    }

    /** Releases what was opened, newest first. */
    static void unwind(Deque<Runnable> opened, Throwable failure) {
        while (!opened.isEmpty()) {
            try {
                opened.pop().run();
            } catch (Throwable release) {
                log.warn("Release after a failed OpenCL initialization failed", release);
                failure.addSuppressed(release); // and go on: the rest still have to be released
            }
        }
    }

    private static final class LwjglDriver implements Driver {

        @Override
        public long device() {
            try (var stack = stackPush()) {
                var numPlatforms = stack.mallocInt(1);
                var errcode = clGetPlatformIDs((PointerBuffer) null, numPlatforms);
                if (errcode != CL_SUCCESS || numPlatforms.get(0) == 0) {
                    throw new RuntimeException("No OpenCL platforms found");
                }

                var platforms = stack.mallocPointer(1);
                clGetPlatformIDs(platforms, (int[]) null);
                var platform = platforms.get(0);

                var numDevices = stack.mallocInt(1);
                var result = clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, null, numDevices);
                var type = CL_DEVICE_TYPE_GPU;
                if (result != CL_SUCCESS || numDevices.get(0) == 0) {
                    type = CL_DEVICE_TYPE_CPU;
                    result = clGetDeviceIDs(platform, type, null, numDevices);
                    if (result != CL_SUCCESS || numDevices.get(0) == 0) {
                        throw new RuntimeException("No OpenCL devices found (tried GPU and CPU)");
                    }
                }

                var devices = stack.mallocPointer(1);
                clGetDeviceIDs(platform, type, devices, (int[]) null);
                return devices.get(0);
            }
        }

        @Override
        public long createContext(long device) {
            try (var stack = stackPush()) {
                var error = stack.mallocInt(1);
                var context = clCreateContext(null, device, null, 0L, error);
                if (error.get(0) != CL_SUCCESS) {
                    throw new RuntimeException("Failed to create OpenCL context: " + error.get(0));
                }
                return context;
            }
        }

        @Override
        public long createQueue(long context, long device, long properties) {
            try (var stack = stackPush()) {
                var error = stack.mallocInt(1);
                var queue = clCreateCommandQueue(context, device, properties, error);
                if (error.get(0) != CL_SUCCESS) {
                    throw new RuntimeException("Failed to create OpenCL command queue: " + error.get(0));
                }
                return queue;
            }
        }

        @Override
        public void releaseQueue(long queue) {
            var code = clReleaseCommandQueue(queue);
            if (code != CL_SUCCESS) {
                throw new RuntimeException("clReleaseCommandQueue returned " + code);
            }
        }

        @Override
        public void releaseContext(long context) {
            var code = clReleaseContext(context);
            if (code != CL_SUCCESS) {
                throw new RuntimeException("clReleaseContext returned " + code);
            }
        }
    }

    /**
     * Does nothing: the context lives as long as the process.
     *
     * @deprecated see {@link #release()}
     */
    @Deprecated
    public void forceCleanup() {
        log.debug("forceCleanup() called and ignored");
    }
}
