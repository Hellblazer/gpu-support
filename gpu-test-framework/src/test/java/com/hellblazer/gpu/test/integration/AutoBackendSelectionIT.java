package com.hellblazer.luciferase.gpu.test.integration;

import com.hellblazer.luciferase.gpu.test.CICompatibleGPUTest;
import com.hellblazer.luciferase.gpu.test.KernelResourceLoader;
import com.hellblazer.luciferase.gpu.test.metal.MetalKernel;
import com.hellblazer.luciferase.gpu.test.opencl.ESVODataStructures;
import com.hellblazer.luciferase.gpu.test.support.TestSupportMatrix;
import com.hellblazer.luciferase.resource.testing.DeviceRequirement;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.lwjgl.PointerBuffer;
import org.lwjgl.system.MemoryStack;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.TimeUnit;

import static com.hellblazer.luciferase.resource.testing.DeviceRequirement.assumeDevice;
import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;
import static org.lwjgl.opencl.CL10.*;
import static org.lwjgl.system.MemoryUtil.memAlloc;
import static org.lwjgl.system.MemoryUtil.memFree;

/**
 * Integration test that selects the best available GPU backend and adds two vectors on it, with the kernels this
 * module carries for OpenCL and Metal. There is no OpenGL or Vulkan executor.
 */
public class AutoBackendSelectionIT extends CICompatibleGPUTest {
    
    private static final Logger log = LoggerFactory.getLogger(AutoBackendSelectionIT.class);
    
    private static GPUBackend selectedBackend;
    private static TestSupportMatrix supportMatrix;
    
    public enum GPUBackend {
        METAL("Metal 3", 100),
        OPENCL("OpenCL", 90),
        OPENGL("OpenGL Compute", 80),
        VULKAN("Vulkan", 95),
        MOCK("CPU Mock", 10);
        
        private final String name;
        private final int priority;
        
        GPUBackend(String name, int priority) {
            this.name = name;
            this.priority = priority;
        }
        
        public String getName() { return name; }
        public int getPriority() { return priority; }
    }
    
    @BeforeAll
    static void selectBestBackend() {
        supportMatrix = new TestSupportMatrix();
        
        log.info("=== GPU BACKEND AUTO-SELECTION ===");
        log.info("Platform: {}", supportMatrix.getCurrentPlatform().getDescription());
        log.info("CI Environment: {}", supportMatrix.isCIEnvironment());
        
        // Select backend based on platform and availability
        selectedBackend = determineOptimalBackend();
        
        log.info("Selected Backend: {} (Priority: {})", 
            selectedBackend.getName(), selectedBackend.getPriority());
        log.info("================================");
    }
    
    private static GPUBackend determineOptimalBackend() {
        // In CI, always use mock
        if (supportMatrix.isCIEnvironment()) {
            return GPUBackend.MOCK;
        }
        
        // Platform-specific selection: Metal first, where its runner works (macOS on arm64)
        if (supports(TestSupportMatrix.Backend.METAL) && MetalKernel.supported()) {
            return GPUBackend.METAL;
        }
        
        // Check OpenCL availability (cross-platform)
        if (supports(TestSupportMatrix.Backend.OPENCL)) {
            return GPUBackend.OPENCL;
        }
        
        // Fallback to mock
        return GPUBackend.MOCK;
    }

    private static boolean supports(TestSupportMatrix.Backend backend) {
        return supportMatrix.getBackendSupport(backend) == TestSupportMatrix.SupportLevel.FULL;
    }
    
    @Test
    @DisplayName("Execute compute workload on auto-selected backend")
    void testAutoBackendCompute() {
        computeOnSelectedBackend();
    }

    /** A wall-clock bound, so not part of the default run: {@code -Dgpu.test.excludedGroups=none} includes it. */
    @Test
    @Tag("performance")
    @DisplayName("The auto-selected backend finishes in under 100 ms, the kernel's build and the copies included")
    void testAutoBackendComputeTime() {
        var msTime = computeOnSelectedBackend();

        assertTrue(msTime < 100, "GPU computation should complete in < 100ms, took " + msTime);
    }

    /** Adds two vectors on the selected backend, checks the result, and returns how long the backend took in ms. */
    private float computeOnSelectedBackend() {
        assumeDevice(selectedBackend != GPUBackend.MOCK, "no GPU backend");
        log.info("Executing compute workload on {}", selectedBackend.getName());
        
        // Create compute task
        int dataSize = 10000;
        float[] inputData = generateTestData(dataSize);
        float[] addends = generateAddends(dataSize);
        float[] results = new float[dataSize];
        var device = selectedBackend == GPUBackend.OPENCL ? openCLDevice() : 0L;
        
        // Execute based on selected backend
        long startTime = System.nanoTime();
        
        executeWithBackend(selectedBackend, device, kernelFor(selectedBackend), inputData, addends, results);
        
        long elapsed = System.nanoTime() - startTime;
        float msTime = elapsed / 1_000_000.0f;
        
        // Verify results
        verifyComputeResults(inputData, addends, results);
        
        log.info("Compute completed in {} ms on {}", String.format("%.3f", msTime), selectedBackend.getName());
        log.info("Throughput: {} operations/sec", String.format("%.0f", (dataSize / msTime) * 1000));
        return msTime;
    }
    
    @Test
    @DisplayName("Parallel execution across available backends")
    void testParallelBackendExecution() {
        log.info("Testing parallel execution across available backends");
        
        var backends = deviceBackends();
        log.info("Device backends: {}", backends);
        var device = backends.contains(GPUBackend.OPENCL) ? openCLDevice() : 0L;
        
        int dataSize = 1000;
        float[] inputData = generateTestData(dataSize);
        float[] addends = generateAddends(dataSize);
        
        // Execute on all device backends in parallel
        var futures = backends.stream()
            .map(backend -> CompletableFuture.supplyAsync(() -> {
                float[] results = new float[dataSize];
                long start = System.nanoTime();
                executeWithBackend(backend, device, kernelFor(backend), inputData, addends, results);
                return new BackendResult(backend.getName(), results, System.nanoTime() - start);
            }))
            .toList();
        
        // A backend that fails fails the test
        for (var future : futures) {
            var result = assertDoesNotThrow(() -> future.get(30, TimeUnit.SECONDS), "backend execution failed");
            verifyComputeResults(inputData, addends, result.results);
            log.info("Backend {} completed in {} ms",
                result.backend, String.format("%.3f", result.elapsedNanos / 1_000_000.0f));
        }
    }
    
    /** An executor that quietly computed on the CPU would not notice that its kernel does not build. */
    @Test
    @DisplayName("A kernel that does not build fails the backend")
    void testKernelThatDoesNotBuildFailsTheBackend() {
        var backends = deviceBackends();
        var device = backends.contains(GPUBackend.OPENCL) ? openCLDevice() : 0L;
        float[] inputData = generateTestData(16);
        float[] addends = generateAddends(16);
        
        for (var backend : backends) {
            float[] results = new float[16];

            assertThrows(RuntimeException.class,
                         () -> executeWithBackend(backend, device, "kernel void vector_add( {", inputData, addends,
                                                  results),
                         backend.getName());

            assertArrayEquals(new float[16], results, backend.getName() + " gave results without a kernel");
        }
    }
    
    /** The backends with an executor that this host has; the test is skipped, or fails, when it has none. */
    private static List<GPUBackend> deviceBackends() {
        var backends = new ArrayList<GPUBackend>();
        if (supports(TestSupportMatrix.Backend.OPENCL)) {
            backends.add(GPUBackend.OPENCL);
        }
        DeviceRequirement.require(!backends.isEmpty(), "no OpenCL");
        if (supports(TestSupportMatrix.Backend.METAL) && MetalKernel.supported()) {
            backends.add(GPUBackend.METAL);
        }
        assumeDevice(!backends.isEmpty(), "no GPU backend");
        return backends;
    }

    // Backend-specific execution methods
    
    private static String kernelFor(GPUBackend backend) {
        return KernelResourceLoader.loadKernel(backend == GPUBackend.METAL ? "shaders/metal_vector_add.metal"
                                                                          : "kernels/vector_add.cl");
    }

    /** The first device of the first OpenCL platform; to be asked for on the test's own thread. */
    private long openCLDevice() {
        var devices = discoverDevices(realPlatforms().get(0).platformId(), CL_DEVICE_TYPE_ALL);
        assumeDevice(!devices.isEmpty(), "no OpenCL device");
        return devices.get(0).deviceId();
    }

    private void executeMetalCompute(String source, float[] a, float[] b, float[] output) {
        log.debug("Executing Metal compute shader");
        var left = bytesOf(a);
        var right = bytesOf(b);
        var sum = bytesOf(output);
        try {
            MetalKernel.run(source, "vector_add", a.length, left, right, sum);
            sum.asFloatBuffer().get(output);
        } finally {
            memFree(left);
            memFree(right);
            memFree(sum);
        }
    }
    
    private void executeOpenCLCompute(long device, String source, float[] a, float[] b, float[] output) {
        log.debug("Executing OpenCL kernel");
        var left = bytesOf(a);
        var right = bytesOf(b);
        var sum = bytesOf(output);
        try (var stack = MemoryStack.stackPush()) {
            var error = stack.mallocInt(1);
            long context = clCreateContext((PointerBuffer) null, device, null, 0, error);
            checkCLError(error.get(0));
            try {
                long queue = clCreateCommandQueue(context, device, 0, error);
                checkCLError(error.get(0));
                long program = ESVODataStructures.BufferUtils.compileProgram(context, source);
                long kernel = clCreateKernel(program, "vector_add", error);
                checkCLError(error.get(0));
                var memory = new long[3];
                var host = new ByteBuffer[] { left, right, sum };
                for (int i = 0; i < memory.length; i++) {
                    memory[i] = clCreateBuffer(context, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, host[i], error);
                    checkCLError(error.get(0));
                    checkCLError(clSetKernelArg1p(kernel, i, memory[i]));
                }
                checkCLError(clSetKernelArg1i(kernel, 3, a.length));
                checkCLError(clEnqueueNDRangeKernel(queue, kernel, 1, null, stack.pointers(a.length), null, null,
                                                    null));
                checkCLError(clEnqueueReadBuffer(queue, memory[2], true, 0, sum, null, null));
                sum.asFloatBuffer().get(output);
                for (var mem : memory) {
                    clReleaseMemObject(mem);
                }
                clReleaseKernel(kernel);
                clReleaseProgram(program);
                clReleaseCommandQueue(queue);
            } finally {
                clReleaseContext(context);
            }
        } finally {
            memFree(left);
            memFree(right);
            memFree(sum);
        }
    }
    
    private void executeOpenGLCompute() {
        assumeTrue(false, "OpenGL compute is not implemented in this test");
    }
    
    private void executeVulkanCompute() {
        assumeTrue(false, "Vulkan compute is not implemented in this test");
    }
    
    private void executeCPUMock(float[] a, float[] b, float[] output) {
        log.debug("Executing CPU mock implementation");
        for (int i = 0; i < a.length; i++) {
            output[i] = a[i] + b[i];
        }
    }
    
    private void executeWithBackend(GPUBackend backend, long openCLDevice, String source, float[] a, float[] b,
                                    float[] output) {
        switch (backend) {
            case METAL -> executeMetalCompute(source, a, b, output);
            case OPENCL -> executeOpenCLCompute(openCLDevice, source, a, b, output);
            case OPENGL -> executeOpenGLCompute();
            case VULKAN -> executeVulkanCompute();
            case MOCK -> executeCPUMock(a, b, output);
        }
    }
    
    // Helper methods
    
    /** The floats as native bytes; the caller frees them. */
    private static ByteBuffer bytesOf(float[] floats) {
        var bytes = memAlloc(floats.length * Float.BYTES);
        bytes.asFloatBuffer().put(floats);
        return bytes;
    }

    private float[] generateTestData(int size) {
        float[] data = new float[size];
        for (int i = 0; i < size; i++) {
            data[i] = (float) (Math.sin(i * 0.01f) * 100);
        }
        return data;
    }
    
    private float[] generateAddends(int size) {
        float[] data = new float[size];
        for (int i = 0; i < size; i++) {
            data[i] = i * 0.5f + 1.0f;
        }
        return data;
    }
    
    private void verifyComputeResults(float[] a, float[] b, float[] output) {
        var expected = new float[a.length];
        executeCPUMock(a, b, expected);
        assertArrayEquals(expected, output, 0.001f, "the device's result");
    }
    
    private record BackendResult(String backend, float[] results, long elapsedNanos) {}
}
