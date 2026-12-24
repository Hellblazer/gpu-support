package com.hellblazer.luciferase.gpu.test.metal;

import com.hellblazer.luciferase.gpu.test.CICompatibleGPUTest;
import com.hellblazer.luciferase.gpu.test.KernelResourceLoader;
import com.hellblazer.luciferase.gpu.test.opencl.ESVODataStructures;
import com.hellblazer.luciferase.resource.testing.DeviceRequirement;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.DisabledIfEnvironmentVariable;
import org.lwjgl.bgfx.*;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.system.Platform;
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
    
    private static String unavailable;

    @BeforeAll
    static void checkMetalAvailability() {
        unavailable = tryMetal();
    }

    /**
     * bgfx is what only {@link #testComputeBuffersGetValidHandles} uses. The other tests run Metal through
     * {@link MetalKernel}, and must not be skipped because bgfx does not start.
     */
    private static void assumeBgfx() {
        assumeTrue(Platform.get() == Platform.MACOSX, "Metal only available on macOS");
        DeviceRequirement.assumeDevice(unavailable == null, unavailable);
    }

    /** @return why bgfx cannot use Metal here, or null when it can */
    private static String tryMetal() {
        if (Platform.get() != Platform.MACOSX) {
            return "Metal only available on macOS";
        }

        // Try to initialize bgfx with Metal backend
        try {
            BGFXInit init = metalInit();
            try {
                if (!bgfx_init(init)) {
                    return "bgfx did not initialize its Metal backend";
                }
                log.info("Metal backend initialized successfully via bgfx");
                bgfx_shutdown();
                return null;
            } finally {
                init.free();
            }
        } catch (Exception | LinkageError e) {
            return "Metal initialization failed: " + e.getMessage();
        }
    }
    
    @Test
    public void testComputeBuffersGetValidHandles() {
        assumeBgfx();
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
        assumeTrue(MetalKernel.supported(), "the Metal kernel runner needs macOS on arm64");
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

    // The box is two MSL float3, sixteen bytes each; rays and results are those of ESVODataStructures
    private static final int BOX_BYTES = 32; // min 0, max 16

    private static final float[] BOX_MIN = { -1.0f, -2.0f, -0.5f };
    private static final float[] BOX_MAX = { 1.5f, 1.0f, 2.0f };
    private static final float   T_MIN   = 0.001f;
    private static final float   T_MAX   = 100.0f;

    private static final int SEEDED  = 1024;
    private static final int LIMITED = 128; // of each of the three kinds added after the seeded rays

    /** The ray-box kernel against the same slab test on the CPU, over seeded rays. */
    @Test
    public void testMetalRayTraversal() {
        var rays = rays();
        var results = trace(rays);

        int hits = 0;
        int normals = 0;
        for (int i = 0; i < rays.length; i++) {
            // the box's stretch of the ray and the ray's own have to overlap
            var slab = slab(rays[i]);
            float near = Math.max(slab[0], rays[i][6]);
            boolean expected = near <= Math.min(slab[1], rays[i][7]);
            if (i >= SEEDED) {
                // by construction, whatever the line above says: beyond tMax, before tMin, then ending inside
                assertEquals(i >= SEEDED + 2 * LIMITED, expected, "reference for ray " + i);
            }
            var result = results[i];
            assertEquals(expected ? 1 : 0, result.hit, "hit of ray " + i);
            if (expected) {
                hits++;
                assertEquals(near, result.t, 1e-3f, "t of ray " + i);
                var normal = entryNormal(rays[i]);
                if (normal != null) {
                    normals++;
                    assertNormal(normal, result, "ray " + i);
                }
            } else {
                assertEquals(1e30f, result.t, "t of ray " + i);
                assertNormal(new float[3], result, "miss " + i);
            }
        }
        assertTrue(hits > rays.length / 10 && hits < rays.length * 9 / 10, "one-sided rays: " + hits + " hits");
        assertTrue(normals > hits * 3 / 4, normals + " normals compared of " + hits + " hits");
        // two that can be checked by hand: into the face at x = -1, and away from it
        assertEquals(1, results[0].hit);
        assertEquals(4.0f, results[0].t, 1e-3f);
        assertNormal(new float[] { -1, 0, 0 }, results[0], "into the face at x = -1");
        assertEquals(0, results[1].hit);
    }

    /** From each of the six sides, straight and at a slant: the normal is that of the face entered. */
    @Test
    public void testMetalRayNormalOfEachFace() {
        float[] centre = { 0.25f, -0.5f, 0.75f };
        for (int axis = 0; axis < 3; axis++) {
            for (int side : new int[] { -1, 1 }) {
                for (float slant : new float[] { 0.0f, 0.1f }) {
                    var ray = new float[] { centre[0], centre[1], centre[2], slant, slant, slant, 0, 100 };
                    ray[axis] = centre[axis] + side * 5;
                    ray[3 + axis] = -side;
                    var expected = new float[3];
                    expected[axis] = side;

                    var result = trace(ray)[0];

                    assertEquals(1, result.hit, "axis " + axis + " side " + side + " slant " + slant);
                    assertNormal(expected, result, "axis " + axis + " side " + side + " slant " + slant);
                }
            }
        }
    }

    /** A ray along an axis in one of the box's face planes is on the box; a hair outside it is not. */
    @Test
    public void testMetalRayInAFacePlane() {
        float[] centre = { 0.25f, -0.5f, 0.75f };
        for (int along = 0; along < 3; along++) {
            for (int across = 0; across < 3; across++) {
                if (across == along) {
                    continue;
                }
                for (boolean low : new boolean[] { true, false }) {
                    var ray = new float[] { centre[0], centre[1], centre[2], 0, 0, 0, 0, 100 };
                    ray[along] = BOX_MIN[along] - 4;
                    ray[3 + along] = 1;
                    ray[across] = low ? BOX_MIN[across] : BOX_MAX[across];
                    var beside = ray.clone();
                    beside[across] += low ? -1e-4f : 1e-4f;
                    var which = "along " + along + " in the " + (low ? "low" : "high") + " face of " + across;

                    var results = trace(ray, beside);

                    assertEquals(1, results[0].hit, which);
                    assertEquals(4.0f, results[0].t, 1e-5f, which);
                    assertEquals(0, results[1].hit, "beside, " + which);
                }
            }
        }
    }

    /** A negative tMin reaches behind the origin. */
    @Test
    public void testMetalRayBehindTheOrigin() {
        var ray = new float[] { 5, 0, 0, 1, 0, 0, -10, 0 };
        var ahead = ray.clone();
        ahead[6] = 0;
        ahead[7] = 100;

        var results = trace(ray, ahead);

        assertEquals(1, results[0].hit);
        assertEquals(-6.0f, results[0].t, 1e-5f);
        assertEquals(0, results[1].hit);
    }

    /** Runs the shader over the rays against the box from {@code BOX_MIN} to {@code BOX_MAX}. */
    private static ESVODataStructures.IntersectionResult[] trace(float[]... rays) {
        assumeTrue(MetalKernel.supported(), "the Metal kernel runner needs macOS on arm64");
        ByteBuffer rayBuffer = MemoryUtil.memAlloc(rays.length * ESVODataStructures.Ray.SIZE_BYTES);
        ByteBuffer box = MemoryUtil.memCalloc(BOX_BYTES);
        ByteBuffer buffer = MemoryUtil.memCalloc(rays.length * ESVODataStructures.IntersectionResult.SIZE_BYTES);
        try {
            for (int axis = 0; axis < 3; axis++) {
                box.putFloat(axis * Float.BYTES, BOX_MIN[axis]);
                box.putFloat(16 + axis * Float.BYTES, BOX_MAX[axis]);
            }
            for (var values : rays) {
                var ray = new ESVODataStructures.Ray();
                ray.originX = values[0];
                ray.originY = values[1];
                ray.originZ = values[2];
                ray.directionX = values[3];
                ray.directionY = values[4];
                ray.directionZ = values[5];
                ray.tMin = values[6];
                ray.tMax = values[7];
                rayBuffer.put(ray.toBuffer());
            }
            rayBuffer.flip();

            MetalKernel.run(KernelResourceLoader.loadKernel("shaders/metal_ray_traversal.metal"), "ray_traversal",
                            rays.length, rayBuffer, box, buffer);

            var results = new ESVODataStructures.IntersectionResult[rays.length];
            var read = buffer.duplicate().order(buffer.order());
            for (int i = 0; i < rays.length; i++) {
                results[i] = ESVODataStructures.IntersectionResult.fromBuffer(read);
            }
            return results;
        } finally {
            MemoryUtil.memFree(rayBuffer);
            MemoryUtil.memFree(box);
            MemoryUtil.memFree(buffer);
        }
    }

    private static void assertNormal(float[] expected, ESVODataStructures.IntersectionResult result, String which) {
        assertArrayEquals(expected, new float[] { result.normalX + 0.0f, result.normalY + 0.0f,
                                                  result.normalZ + 0.0f }, "normal of " + which);
    }

    /** The normal of the face the ray's line enters the box by, or null where it enters too near an edge to say. */
    private static float[] entryNormal(float[] ray) {
        var near = new float[3];
        for (int axis = 0; axis < 3; axis++) {
            near[axis] = Math.min((BOX_MIN[axis] - ray[axis]) / ray[3 + axis],
                                  (BOX_MAX[axis] - ray[axis]) / ray[3 + axis]);
        }
        int face = near[0] >= near[1] && near[0] >= near[2] ? 0 : near[1] >= near[2] ? 1 : 2;
        for (int axis = 0; axis < 3; axis++) {
            if (axis != face && near[face] - near[axis] < 1e-4f) {
                return null;
            }
        }
        var normal = new float[3];
        normal[face] = ray[3 + face] > 0 ? -1 : 1;
        return normal;
    }

    /**
     * Rays as origin, direction, tMin, tMax. {@code SEEDED} of them run from {@code T_MIN} to {@code T_MAX}.
     * Then some of those that hit come again with other limits: {@code tMax} short of the box, {@code tMin}
     * past it, and {@code tMax} inside it. Ones that graze the box or run nearly along an axis are left out:
     * there the GPU's fast math and the CPU may differ.
     */
    private static float[][] rays() {
        var rays = new float[SEEDED + 3 * LIMITED][];
        rays[0] = new float[] { -5.0f, 0.1f, 0.2f, 1.0f, 0.01f, 0.01f, T_MIN, T_MAX };
        rays[1] = new float[] { -5.0f, 0.1f, 0.2f, -1.0f, 0.01f, 0.01f, T_MIN, T_MAX };
        var random = new Random(42);
        for (int i = 2; i < SEEDED; ) {
            var ray = new float[] { 0, 0, 0, 0, 0, 0, T_MIN, T_MAX };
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
        int limited = 0;
        for (int i = 2; limited < LIMITED; i++) {
            var slab = slab(rays[i]);
            if (slab[0] < 0.1f || slab[1] - slab[0] < 0.02f) {
                continue; // not a hit well in front of the origin
            }
            var beyond = rays[i].clone();
            beyond[7] = slab[0] * (0.25f + 0.5f * random.nextFloat());
            var before = rays[i].clone();
            before[6] = slab[1] * (1.25f + random.nextFloat());
            before[7] = before[6] * 2;
            var inside = rays[i].clone();
            inside[7] = (slab[0] + slab[1]) / 2;
            rays[SEEDED + limited] = beyond;
            rays[SEEDED + LIMITED + limited] = before;
            rays[SEEDED + 2 * LIMITED + limited] = inside;
            limited++;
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
        assumeTrue(MetalKernel.supported(), "the Metal kernel runner needs macOS on arm64");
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
