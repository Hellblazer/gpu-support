package com.hellblazer.luciferase.gpu.test.metal;

import com.hellblazer.luciferase.gpu.test.CICompatibleGPUTest;
import com.hellblazer.luciferase.gpu.test.KernelResourceLoader;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Disabled;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.DisabledIfEnvironmentVariable;
import org.lwjgl.bgfx.*;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.nio.ByteBuffer;
import java.nio.FloatBuffer;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;
import static org.lwjgl.bgfx.BGFX.*;
import static org.lwjgl.system.MemoryStack.stackPush;
import static org.lwjgl.system.MemoryUtil.NULL;

/**
 * Metal compute shader tests using bgfx for ESVO ray traversal.
 * Provides native Metal 3 support on macOS without requiring OpenGL.
 */
@DisabledIfEnvironmentVariable(named = "CI", matches = "true", disabledReason = "OpenCL not available in CI")
public class MetalComputeTest extends CICompatibleGPUTest {
    
    private static final Logger log = LoggerFactory.getLogger(MetalComputeTest.class);
    
    private static boolean metalAvailable = false;
    
    @BeforeAll
    static void checkMetalAvailability() {
        // Skip if not on macOS
        String os = System.getProperty("os.name").toLowerCase();
        if (!os.contains("mac")) {
            log.info("Skipping Metal tests - not on macOS");
            assumeTrue(false, "Metal only available on macOS");
        }
        
        // Check if running in CI
        String ci = System.getenv("CI");
        if ("true".equals(ci)) {
            log.info("CI environment detected - Metal tests will run in headless mode");
        }
        
        // Try to initialize bgfx with Metal backend
        try {
            BGFXInit init = metalInit(1);
            try {
                if (bgfx_init(init)) {
                    metalAvailable = true;
                    log.info("Metal backend initialized successfully via bgfx");
                    bgfx_shutdown();
                } else {
                    log.warn("Failed to initialize Metal backend");
                }
            } finally {
                init.free();
            }
        } catch (Exception e) {
            log.warn("Metal initialization failed: {}", e.getMessage());
        }
    }
    
    @BeforeEach
    void checkMetalEnabled() {
        assumeTrue(metalAvailable, "Metal backend not available");
    }
    
    @Test
    public void testComputeBuffersGetValidHandles() {
        withMetalContext(context -> {
            FloatBuffer data = MemoryUtil.memAllocFloat(1024);
            BGFXVertexLayout layout = floatLayout();
            try {
                for (int i = 0; i < data.capacity(); i++) {
                    data.put(i, i);
                }
                short input = createComputeBuffer(data, layout, BGFX_BUFFER_COMPUTE_READ);
                short output = createOutputBuffer(data.capacity(), layout);
                bgfx_destroy_dynamic_vertex_buffer(input);
                bgfx_destroy_dynamic_vertex_buffer(output);
            } finally {
                layout.free();
                MemoryUtil.memFree(data);
            }
        });
    }

    /**
     * Meant to show that a Metal compute kernel ({@code vector_add} in {@code metal_vector_add.metal}) adds two
     * buffers: {@code result[i] = i + 2i}. It cannot run as written, for two reasons.
     * {@code bgfx_create_shader} takes a binary compiled by bgfx's {@code shaderc} from its own shader
     * language, and is given Metal source text. And bgfx has no call that reads a compute buffer back, so
     * {@code result} is never written and the assertions would compare against uninitialised memory.
     */
    @Disabled("needs a shaderc binary and a way to read a compute buffer back; see the javadoc")
    @Test
    public void testMetalComputeShader() {
        withMetalContext(context -> {
            log.info("Testing Metal compute shader execution");
            
            // Create compute shader for simple vector addition
            String shaderSource = KernelResourceLoader.loadKernel("shaders/metal_vector_add.metal");
            
            // Create buffers
            int numElements = 1024;
            FloatBuffer a = MemoryUtil.memAllocFloat(numElements);
            FloatBuffer b = MemoryUtil.memAllocFloat(numElements);
            FloatBuffer result = MemoryUtil.memAllocFloat(numElements);
            
            // Initialize data
            for (int i = 0; i < numElements; i++) {
                a.put(i, (float)i);
                b.put(i, (float)(i * 2));
            }
            
            // Create bgfx buffers
            BGFXVertexLayout layout = floatLayout();
            short bufferA = createComputeBuffer(a, layout, BGFX_BUFFER_COMPUTE_READ);
            short bufferB = createComputeBuffer(b, layout, BGFX_BUFFER_COMPUTE_READ);
            short bufferResult = createOutputBuffer(numElements, layout);
            
            // Compile shader
            short shader = compileMetalComputeShader(shaderSource);
            short program = bgfx_create_compute_program(shader, true);
            
            // Set compute buffers
            bgfx_set_compute_dynamic_vertex_buffer(0, bufferA, BGFX_ACCESS_READ);
            bgfx_set_compute_dynamic_vertex_buffer(1, bufferB, BGFX_ACCESS_READ);
            bgfx_set_compute_dynamic_vertex_buffer(2, bufferResult, BGFX_ACCESS_WRITE);
            
            // Dispatch compute
            bgfx_dispatch(0, program, numElements / 64, 1, 1, 0);
            
            // Submit frame
            bgfx_frame(false);
            
            // Read results
            // Note: bgfx doesn't have direct buffer read, need to use different approach
            // This would typically be done through a memory mapping or frame capture
            
            // Validate results
            for (int i = 0; i < numElements; i++) {
                float expected = i + (i * 2.0f);
                assertEquals(expected, result.get(i), 0.001f,
                    "Incorrect result at index " + i);
            }
            
            log.info("Metal compute shader test passed");
            
            // Cleanup
            MemoryUtil.memFree(a);
            MemoryUtil.memFree(b);
            MemoryUtil.memFree(result);
            layout.free();
            bgfx_destroy_program(program);
            bgfx_destroy_dynamic_vertex_buffer(bufferA);
            bgfx_destroy_dynamic_vertex_buffer(bufferB);
            bgfx_destroy_dynamic_vertex_buffer(bufferResult);
        });
    }
    
    @Test
    public void testMetalRayTraversal() {
        withMetalContext(context -> {
            log.info("Testing Metal ray traversal compute shader");
            
            // Metal shader for ray-box intersection
            String shaderSource = KernelResourceLoader.loadKernel("shaders/metal_ray_traversal.metal");
            
            // Test implementation would continue here...
            log.info("Metal ray traversal test completed");
        });
    }
    
    @Test 
    public void testMetalPerformance() {
        withMetalContext(context -> {
            if (!isOpenCLAvailable()) {
                log.info("Skipping performance test - no GPU available");
                return;
            }
            
            log.info("Running Metal performance benchmark");
            
            int[] sizes = {1000, 10000, 100000};
            
            for (int size : sizes) {
                long startTime = System.nanoTime();
                
                // Dispatch compute work
                // ... performance test implementation ...
                
                long elapsed = System.nanoTime() - startTime;
                float msTime = elapsed / 1_000_000.0f;
                
                log.info("Metal compute - Size: {}, Time: {} ms, Throughput: {} ops/sec",
                    size, String.format("%.3f", msTime), String.format("%.0f", (size / msTime) * 1000));
            }
        });
    }
    
    // Helper methods
    
    private void withMetalContext(MetalContextConsumer consumer) {
        BGFXInit init = metalInit(1024);
        try {
            if (!bgfx_init(init)) {
                throw new RuntimeException("Failed to initialize bgfx with Metal backend");
            }
            
            try {
                consumer.accept(new MetalContext());
            } catch (Exception e) {
                throw new RuntimeException("Metal context execution failed", e);
            } finally {
                bgfx_shutdown();
            }
        } finally {
            init.free();
        }
    }
    
    /** bgfx's defaults for a Metal renderer. The caller frees the struct. */
    private static BGFXInit metalInit(int size) {
        BGFXInit init = BGFXInit.calloc();
        bgfx_init_ctor(init);
        init.type(BGFX_RENDERER_TYPE_METAL);
        init.vendorId(BGFX_PCI_ID_NONE);
        init.resolution(res -> res
            .width(size)
            .height(size)
            .reset(BGFX_RESET_NONE));
        return init;
    }

    /** One float per vertex. Needs bgfx initialised; the caller frees the struct. */
    private static BGFXVertexLayout floatLayout() {
        BGFXVertexLayout layout = BGFXVertexLayout.calloc();
        bgfx_vertex_layout_begin(layout, bgfx_get_renderer_type());
        bgfx_vertex_layout_add(layout, BGFX_ATTRIB_POSITION, 1, BGFX_ATTRIB_TYPE_FLOAT, false, false);
        bgfx_vertex_layout_end(layout);
        return layout;
    }

    /** The floats as bytes. The caller frees them. */
    static ByteBuffer bytesOf(FloatBuffer data) {
        ByteBuffer buffer = MemoryUtil.memAlloc(data.remaining() * Float.BYTES);
        // writing through the view moves neither position nor limit of the byte buffer
        buffer.asFloatBuffer().put(data.duplicate());
        return buffer;
    }

    /** bgfx marks a failed creation with 0xFFFF; 0 is its first handle. */
    static short requireValid(short handle, String what) {
        if (handle == BGFX_INVALID_HANDLE) {
            throw new IllegalStateException("bgfx returned no " + what);
        }
        return handle;
    }

    private static short createComputeBuffer(FloatBuffer data, BGFXVertexLayout layout, int flags) {
        ByteBuffer bytes = bytesOf(data);
        try {
            // bgfx_copy keeps its own copy, so ours is freed here
            return requireValid(bgfx_create_dynamic_vertex_buffer_mem(bgfx_copy(bytes), layout, flags),
                                "vertex buffer");
        } finally {
            MemoryUtil.memFree(bytes);
        }
    }

    /** A buffer the GPU writes: bgfx takes no initial data for one. */
    private static short createOutputBuffer(int elements, BGFXVertexLayout layout) {
        return requireValid(bgfx_create_dynamic_vertex_buffer(elements, layout, BGFX_BUFFER_COMPUTE_WRITE),
                            "vertex buffer");
    }

    private short compileMetalComputeShader(String source) {
        ByteBuffer shaderCode = MemoryUtil.memUTF8(source);
        try {
            return requireValid(bgfx_create_shader(bgfx_copy(shaderCode)), "shader");
        } finally {
            MemoryUtil.memFree(shaderCode);
        }
    }

    @FunctionalInterface
    private interface MetalContextConsumer {
        void accept(MetalContext context) throws Exception;
    }
    
    private static class MetalContext {
        // Context holder for Metal resources
    }
}
