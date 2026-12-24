package com.hellblazer.luciferase.gpu.test.metal;

import com.hellblazer.luciferase.gpu.test.CICompatibleGPUTest;
import com.hellblazer.luciferase.gpu.test.KernelResourceLoader;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.DisabledIfEnvironmentVariable;
import org.lwjgl.bgfx.*;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.nio.ByteBuffer;
import java.nio.FloatBuffer;
import java.time.Duration;
import java.util.Random;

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
            BGFXInit init = metalInit();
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

    @Test
    public void testMetalComputeShader() {
        assumeTrue(MetalKernel.supported(), "the Metal runner is arm64 only");
        int elements = 1024;
        ByteBuffer a = MemoryUtil.memAlloc(elements * Float.BYTES);
        ByteBuffer b = MemoryUtil.memAlloc(elements * Float.BYTES);
        ByteBuffer result = MemoryUtil.memCalloc(elements * Float.BYTES);
        try {
            for (int i = 0; i < elements; i++) {
                a.putFloat(i * Float.BYTES, i);
                b.putFloat(i * Float.BYTES, i * 2.0f);
            }

            MetalKernel.run(KernelResourceLoader.loadKernel("shaders/metal_vector_add.metal"), "vector_add",
                            elements, a, b, result);

            for (int i = 0; i < elements; i++) {
                assertEquals(i * 3.0f, result.getFloat(i * Float.BYTES), "index " + i);
            }
        } finally {
            MemoryUtil.memFree(a);
            MemoryUtil.memFree(b);
            MemoryUtil.memFree(result);
        }
    }

    // MSL aligns a float3 to 16 bytes, so the shader's structs are these sizes
    private static final int RAY_BYTES    = 48; // origin 0, direction 16, tMin 32, tMax 36
    private static final int BOX_BYTES    = 32; // min 0, max 16
    private static final int RESULT_BYTES = 32; // hit 0, t 4, normal 16

    private static final float[] BOX_MIN = { -1.0f, -2.0f, -0.5f };
    private static final float[] BOX_MAX = { 1.5f, 1.0f, 2.0f };
    private static final float   T_MIN   = 0.001f;

    /** The ray-box kernel against the same slab test on the CPU, over seeded rays. */
    @Test
    public void testMetalRayTraversal() {
        assumeTrue(MetalKernel.supported(), "the Metal runner is arm64 only");
        var rays = seededRays(1024);
        ByteBuffer rayBuffer = MemoryUtil.memCalloc(rays.length * RAY_BYTES);
        ByteBuffer box = MemoryUtil.memCalloc(BOX_BYTES);
        ByteBuffer results = MemoryUtil.memCalloc(rays.length * RESULT_BYTES);
        try {
            for (int axis = 0; axis < 3; axis++) {
                box.putFloat(axis * Float.BYTES, BOX_MIN[axis]);
                box.putFloat(16 + axis * Float.BYTES, BOX_MAX[axis]);
            }
            for (int i = 0; i < rays.length; i++) {
                int at = i * RAY_BYTES;
                for (int axis = 0; axis < 3; axis++) {
                    rayBuffer.putFloat(at + axis * Float.BYTES, rays[i][axis]);
                    rayBuffer.putFloat(at + 16 + axis * Float.BYTES, rays[i][3 + axis]);
                }
                rayBuffer.putFloat(at + 32, T_MIN);
                rayBuffer.putFloat(at + 36, 100.0f);
            }

            MetalKernel.run(KernelResourceLoader.loadKernel("shaders/metal_ray_traversal.metal"), "ray_traversal",
                            rays.length, rayBuffer, box, results);

            int hits = 0;
            for (int i = 0; i < rays.length; i++) {
                var slab = slab(rays[i]);
                boolean expected = slab[0] <= slab[1] && slab[1] >= 0;
                int at = i * RESULT_BYTES;
                assertEquals(expected ? 1 : 0, results.getInt(at), "hit of ray " + i);
                if (expected) {
                    hits++;
                    assertEquals(Math.max(slab[0], T_MIN), results.getFloat(at + 4), 1e-3f, "t of ray " + i);
                } else {
                    assertEquals(1e30f, results.getFloat(at + 4), "t of ray " + i);
                }
                assertEquals(expected ? 1.0f : 0.0f, results.getFloat(at + 16), "normal of ray " + i);
            }
            assertTrue(hits > rays.length / 10 && hits < rays.length * 9 / 10, "one-sided rays: " + hits + " hits");
            // two that can be checked by hand: into the face at x = -1, and away from it
            assertEquals(1, results.getInt(0));
            assertEquals(4.0f, results.getFloat(4), 1e-3f);
            assertEquals(0, results.getInt(RESULT_BYTES));
        } finally {
            MemoryUtil.memFree(rayBuffer);
            MemoryUtil.memFree(box);
            MemoryUtil.memFree(results);
        }
    }

    /**
     * Rays as origin then direction. Ones that graze the box or run nearly along an axis are left out: there
     * the GPU's fast math and the CPU may differ.
     */
    private static float[][] seededRays(int count) {
        var rays = new float[count][];
        rays[0] = new float[] { -5.0f, 0.1f, 0.2f, 1.0f, 0.01f, 0.01f };
        rays[1] = new float[] { -5.0f, 0.1f, 0.2f, -1.0f, 0.01f, 0.01f };
        var random = new Random(42);
        for (int i = 2; i < count; ) {
            var ray = new float[6];
            for (int axis = 0; axis < 3; axis++) {
                ray[axis] = random.nextFloat() * 10 - 5;
                ray[3 + axis] = random.nextFloat() * 6 - 3 - ray[axis];
            }
            var slab = slab(ray);
            if (Math.abs(ray[3]) < 0.01f || Math.abs(ray[4]) < 0.01f || Math.abs(ray[5]) < 0.01f
            || Math.abs(slab[1] - slab[0]) < 0.01f || Math.abs(slab[1]) < 0.01f) {
                continue;
            }
            rays[i++] = ray;
        }
        return rays;
    }

    /** Where the ray's line enters and leaves the box. */
    private static float[] slab(float[] ray) {
        float entry = -Float.MAX_VALUE;
        float exit = Float.MAX_VALUE;
        for (int axis = 0; axis < 3; axis++) {
            float inverse = 1.0f / ray[3 + axis];
            float near = (BOX_MIN[axis] - ray[axis]) * inverse;
            float far = (BOX_MAX[axis] - ray[axis]) * inverse;
            entry = Math.max(entry, Math.min(near, far));
            exit = Math.min(exit, Math.max(near, far));
        }
        return new float[] { entry, exit };
    }

    /**
     * A million additions, with the kernel compiled and the buffers copied there and back. The result is
     * checked by {@link #testMetalComputeShader}.
     */
    @Tag("performance")
    @Test
    public void testMetalPerformance() {
        assumeTrue(MetalKernel.supported(), "the Metal runner is arm64 only");
        int elements = 1 << 20;
        ByteBuffer a = MemoryUtil.memCalloc(elements * Float.BYTES);
        ByteBuffer b = MemoryUtil.memCalloc(elements * Float.BYTES);
        ByteBuffer result = MemoryUtil.memCalloc(elements * Float.BYTES);
        try {
            var source = KernelResourceLoader.loadKernel("shaders/metal_vector_add.metal");
            long start = System.nanoTime();

            MetalKernel.run(source, "vector_add", elements, a, b, result);

            var elapsed = Duration.ofNanos(System.nanoTime() - start);
            log.info("Metal vector add of {} elements: {} ms", elements, elapsed.toMillis());
            assertTrue(elapsed.compareTo(Duration.ofSeconds(2)) < 0, "took " + elapsed);
        } finally {
            MemoryUtil.memFree(a);
            MemoryUtil.memFree(b);
            MemoryUtil.memFree(result);
        }
    }

    // Helper methods
    
    private void withMetalContext(MetalContextConsumer consumer) {
        BGFXInit init = metalInit();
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
    
    /**
     * bgfx's defaults for a headless Metal renderer. With no window bgfx wants a resolution of 0x0, and fails
     * to initialize with any other. The caller frees the struct.
     */
    private static BGFXInit metalInit() {
        BGFXInit init = BGFXInit.calloc();
        bgfx_init_ctor(init);
        init.type(BGFX_RENDERER_TYPE_METAL);
        init.vendorId(BGFX_PCI_ID_NONE);
        init.resolution(res -> res
            .width(0)
            .height(0)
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

    @FunctionalInterface
    private interface MetalContextConsumer {
        void accept(MetalContext context) throws Exception;
    }
    
    private static class MetalContext {
        // Context holder for Metal resources
    }
}
