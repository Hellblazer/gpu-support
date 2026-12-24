package com.hellblazer.luciferase.gpu.test.opencl;

import com.hellblazer.luciferase.gpu.test.CICompatibleGPUTest;
import com.hellblazer.luciferase.gpu.test.KernelResourceLoader;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.DisabledIfEnvironmentVariable;
import org.lwjgl.BufferUtils;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import java.util.function.BiFunction;
import java.util.function.Function;

import static com.hellblazer.luciferase.resource.testing.DeviceRequirement.assumeDevice;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.lwjgl.opencl.CL10.CL_DEVICE_TYPE_ALL;

/**
 * {@code kernels/esvo_raycast.cl} on a device, its buffers written and read through {@link ESVODataStructures}. The
 * expected answers come from {@link EsvoTestTree#cast}, which tests every filled leaf box on the CPU.
 */
@DisabledIfEnvironmentVariable(named = "CI", matches = "true", disabledReason = "OpenCL not available in CI")
class EsvoRaycastKernelGPUTest extends CICompatibleGPUTest {

    private static final Logger log = LoggerFactory.getLogger(EsvoRaycastKernelGPUTest.class);

    @Test
    void theStructSizesAreTheJavaOnes() {
        var sizes = BufferUtils.createByteBuffer(4 * Integer.BYTES);
        var probe = """

                    __kernel void probe_sizes(__global int* out) {
                        out[0] = sizeof(OctreeNode);
                        out[1] = sizeof(Ray);
                        out[2] = sizeof(IntersectionResult);
                        out[3] = sizeof(TraversalParams);
                    }
                    """;
        try (var program = program(probe)) {
            program.run("probe_sizes", 1, -1, sizes);
        }
        assertArrayEquals(new int[] { ESVODataStructures.OctreeNode.SIZE_BYTES, ESVODataStructures.Ray.SIZE_BYTES,
                                      ESVODataStructures.IntersectionResult.SIZE_BYTES,
                                      ESVODataStructures.TraversalParams.SIZE_BYTES },
                          new int[] { sizes.getInt(0), sizes.getInt(4), sizes.getInt(8), sizes.getInt(12) },
                          "sizes of node, ray, result and params");
        assertEquals(ESVODataStructures.TraversalParams.SIZE_BYTES, params(1).toBuffer().remaining());
    }

    /** Java writes every field with its own value; the kernel reads them out, and writes a result Java reads back. */
    @Test
    void everyFieldWrittenByJavaIsReadInItsPlaceByTheKernel() {
        var nodes = BufferUtils.createByteBuffer(2 * ESVODataStructures.OctreeNode.SIZE_BYTES);
        var rays = BufferUtils.createByteBuffer(2 * ESVODataStructures.Ray.SIZE_BYTES);
        for (int element = 0; element < 2; element++) {
            var node = new ESVODataStructures.OctreeNode();
            node.childDescriptor = 100 * element + 1;
            node.contourPointer = 100 * element + 2;
            node.minValue = 100 * element + 3;
            node.maxValue = 100 * element + 4;
            node.attributes = 100 * element + 5;
            nodes.put(node.toBuffer());
            float base = 200 + 100 * element;
            rays.put(new EsvoTestTree.Ray(base + 1, base + 2, base + 3, base + 4, base + 5, base + 6, base + 7,
                                          base + 8).toHost().toBuffer());
        }
        nodes.flip();
        rays.flip();
        var params = new ESVODataStructures.TraversalParams();
        params.maxDepth = 1;
        params.maxIterations = 2;
        params.epsilon = 3;
        params.rootSize = 4;
        params.rootX = 5;
        params.rootY = 6;
        params.rootZ = 7;
        params.beamOptimization = 8;
        params.contourEnabled = 9;
        params.shadowRays = 10;
        params.nodeCount = 11;
        var read = BufferUtils.createByteBuffer(37 * Float.BYTES);
        var results = BufferUtils.createByteBuffer(2 * ESVODataStructures.IntersectionResult.SIZE_BYTES);
        var probe = """

                    __kernel void probe_fields(__global const OctreeNode* nodes, __global const Ray* rays,
                                               __constant TraversalParams* params, __global float* out,
                                               __global IntersectionResult* results) {
                        int k = 0;
                        for (int i = 0; i < 2; i++) {
                            out[k++] = nodes[i].childDescriptor;
                            out[k++] = nodes[i].contourData;
                            out[k++] = nodes[i].minValue;
                            out[k++] = nodes[i].maxValue;
                            out[k++] = nodes[i].attributes;
                            out[k++] = rays[i].originX;
                            out[k++] = rays[i].originY;
                            out[k++] = rays[i].originZ;
                            out[k++] = rays[i].directionX;
                            out[k++] = rays[i].directionY;
                            out[k++] = rays[i].directionZ;
                            out[k++] = rays[i].tMin;
                            out[k++] = rays[i].tMax;
                            results[i].hit = 10 * i + 1;
                            results[i].t = 10 * i + 2;
                            results[i].normalX = 10 * i + 3;
                            results[i].normalY = 10 * i + 4;
                            results[i].normalZ = 10 * i + 5;
                            results[i].voxelValue = 10 * i + 6;
                            results[i].nodeIndex = 10 * i + 7;
                            results[i].iterations = 10 * i + 8;
                        }
                        out[k++] = params->maxDepth;
                        out[k++] = params->maxIterations;
                        out[k++] = params->epsilon;
                        out[k++] = params->rootSize;
                        out[k++] = params->rootX;
                        out[k++] = params->rootY;
                        out[k++] = params->rootZ;
                        out[k++] = params->beamOptimization;
                        out[k++] = params->contourEnabled;
                        out[k++] = params->shadowRays;
                        out[k++] = params->nodeCount;
                    }
                    """;
        try (var program = program(probe)) {
            program.run("probe_fields", 1, -1, nodes, rays, params.toBuffer(), read, results);
        }
        var expected = new float[37];
        int k = 0;
        for (int element = 0; element < 2; element++) {
            for (int field = 1; field <= 5; field++) {
                expected[k++] = 100 * element + field;
            }
            for (int field = 1; field <= 8; field++) {
                expected[k++] = 200 + 100 * element + field;
            }
        }
        for (int field = 1; field <= 11; field++) {
            expected[k++] = field;
        }
        var actual = new float[37];
        read.asFloatBuffer().get(actual);
        assertArrayEquals(expected, actual, "nodes and rays (two each), then params, as the kernel read them");
        for (int i = 0; i < 2; i++) {
            var result = ESVODataStructures.IntersectionResult.fromBuffer(results);
            assertArrayEquals(new float[] { 10 * i + 1, 10 * i + 2, 10 * i + 3, 10 * i + 4, 10 * i + 5, 10 * i + 6,
                                            10 * i + 7, 10 * i + 8 },
                              new float[] { result.hit, result.t, result.normalX, result.normalY, result.normalZ,
                                            result.voxelValue, result.nodeIndex, result.iterations },
                              "result " + i);
        }
    }

    @Test
    void aChildIsFoundByTheChildMaskWhateverTheLeafMaskSays() {
        var tree = unit(new EsvoTestTree.Node(0).child(0, new EsvoTestTree.Node(5)));
        tree.nodes[0].childDescriptor = 1 << 17 | 1 << 8; // childMask 1, leafMask 0

        var result = cast(tree, alongX(-1, 0.25f, 0.25f)).getFirst();

        assertHit(result, 5, 1.0f);
    }

    @Test
    void theNearerOfTwoLeafChildrenIsHitFromEitherSide() {
        var tree = unit(new EsvoTestTree.Node(0).child(0, new EsvoTestTree.Node(5))
                                                .child(1, new EsvoTestTree.Node(6)));

        var results = cast(tree, alongX(-2, 0.25f, 0.25f),
                           new EsvoTestTree.Ray(3, 0.25f, 0.25f, -1, 0, 0, 0, 100));

        assertHit(results.get(0), 5, 2.0f);
        assertHit(results.get(1), 6, 2.0f);
        assertArrayEquals(new int[] { 2, 2 }, new int[] { results.get(0).iterations, results.get(1).iterations },
                          "the root and the nearer leaf: the farther one is behind the hit");
        assertArrayEquals(new float[] { 1, 0, 0 },
                          new float[] { results.get(1).normalX, results.get(1).normalY, results.get(1).normalZ });
    }

    /** The voxel is the lower octant of the upper octant: [0.5, 0.75]^3. */
    @Test
    void aChildBoxBelowTheFirstLevelIsPlacedFromItsParent() {
        var tree = unit(new EsvoTestTree.Node(0).child(7, new EsvoTestTree.Node(0).child(0, new EsvoTestTree.Node(9))));

        var results = cast(tree, alongX(-1, 0.625f, 0.625f), alongX(-1, 0.125f, 0.125f),
                           alongX(-1, 0.875f, 0.875f));

        assertHit(results.get(0), 9, 1.5f);
        assertArrayEquals(new float[] { -1, 0, 0 },
                          new float[] { results.get(0).normalX, results.get(0).normalY, results.get(0).normalZ });
        assertEquals(0, results.get(1).hit, "the lower corner of the cube is empty");
        assertEquals(0, results.get(2).hit, "the upper corner of the upper octant is empty");
    }

    /** A voxel includes its faces, so a ray running in one of them hits it: its direction has zero components. */
    @Test
    void aRayInAFacePlaneOfAVoxelHitsIt() {
        var tree = unit(new EsvoTestTree.Node(0).child(0, new EsvoTestTree.Node(5))
                                                .child(3, new EsvoTestTree.Node(6)));

        var results = cast(tree, alongX(-1, 0.5f, 0.25f), alongX(-1, 0.25f, 0.0f));

        assertHit(results.get(0), 5, 1.0f);
        assertHit(results.get(1), 5, 1.0f);
    }

    /**
     * A ray in the middle plane y = 0.5 is in both halves in y at once, so the octant order is no guide: the voxel of
     * octant 1, tried first, begins at t = 1.5 and that of octant 2 at t = 1.
     */
    @Test
    void theNearerVoxelWinsWhereTheOctantOrderCannotTell() {
        var tree = unit(new EsvoTestTree.Node(0).child(1, new EsvoTestTree.Node(6))
                                                .child(2, new EsvoTestTree.Node(5)));

        assertHit(cast(tree, alongX(-1, 0.5f, 0.25f)).getFirst(), 5, 1.0f);
    }

    /** A ray that could not be followed to its answer is neither a miss nor, to the shadow kernel, visible. */
    @Test
    void aTraversalCutShortIsNeitherAMissNorVisible() {
        var tree = unit(full(3, new int[] { 0 }));
        var ray = alongX(-1, 0.06f, 0.07f);

        for (int limit : new int[] { 0, 1, 3 }) {
            var params = params(tree, 23);
            params.maxIterations = limit;
            assertIncomplete(tree, params, ray, limit + " iterations of the four needed");
        }
        var enough = params(tree, 23);
        enough.maxIterations = 4;
        assertEquals(1, cast(tree, enough, ray).getFirst().hit, "four iterations are enough");
        assertArrayEquals(new int[] { 0 }, shadow(tree, enough, ray));
    }

    /** The voxel tried first begins at t = 1.5, and the limit stops the traversal before the one at t = 1. */
    @Test
    void aBestHitThatIsNotYetTheNearestIsNotReportedAsAHit() {
        var tree = unit(new EsvoTestTree.Node(0).child(1, new EsvoTestTree.Node(6))
                                                .child(2, new EsvoTestTree.Node(5)));
        var params = params(tree, 23);
        params.maxIterations = 2;

        assertEquals(ESVODataStructures.IntersectionResult.INCOMPLETE,
                     cast(tree, params, alongX(-1, 0.5f, 0.25f)).getFirst().hit);
    }

    @Test
    void aTreeDeeperThanTheStackIsIncompleteUnlessMaxDepthCutsIt() {
        var ray = alongX(-1, 0x1p-26f, 0x1p-26f);
        var deepest = unit(chain(23, 0));
        assertHit(cast(deepest, params(deepest, 30), ray).getFirst(), 5, 1.0f);

        var tooDeep = unit(chain(24, 0));
        assertIncomplete(tooDeep, params(tooDeep, 30), ray, "24 levels, 23 to hold them");
        assertEquals(0, cast(tooDeep, params(tooDeep, 23), ray).getFirst().hit,
                     "cut at 23 as asked, the node there has no attributes");
    }

    @Test
    void aNodePastNodeCountIsNotRead() {
        var tree = unit(new EsvoTestTree.Node(0).child(0, new EsvoTestTree.Node(5)));
        var ray = alongX(-1, 0.25f, 0.25f);
        var past = alongX(-1, 5.0f, 5.0f);

        var truncated = params(tree, 23);
        truncated.nodeCount = 1;
        assertIncomplete(tree, truncated, ray, "the child is past the count");

        var unset = params(tree, 23);
        unset.nodeCount = 0;
        assertIncomplete(tree, unset, ray, "no count");
        assertIncomplete(tree, unset, past, "no count, a ray that misses the cube");
        assertEquals(0, cast(tree, params(tree, 23), past).getFirst().hit, "with a count it is a miss");

        tree.nodes[0].childDescriptor = 1000 << 17 | 1 << 8;
        assertIncomplete(tree, params(tree, 23), ray, "a child pointer past the buffer");
    }

    @Test
    void defaultParamsNeitherMissNorHideAFilledTree() {
        var tree = unit(full(3, new int[] { 0 }));
        var ray = alongX(-1, 0.06f, 0.07f);

        var counted = new ESVODataStructures.TraversalParams();
        counted.nodeCount = tree.nodes.length;
        assertEquals(1, cast(tree, counted, ray).getFirst().hit, "the node count is all a unit cube needs");
        assertArrayEquals(new int[] { 0 }, shadow(tree, counted, ray));

        assertIncomplete(tree, new ESVODataStructures.TraversalParams(), ray, "nothing set");
    }

    @Test
    void aVoxelBehindTheOriginIsHitWhenTMinReachesIt() {
        var tree = unit(new EsvoTestTree.Node(5));
        var reaching = new EsvoTestTree.Ray(3, 0.5f, 0.5f, 1, 0, 0, -10, 0);
        var not = new EsvoTestTree.Ray(3, 0.5f, 0.5f, 1, 0, 0, 0, 10);

        var results = cast(tree, reaching, not);

        assertHit(results.get(0), 5, -3.0f);
        assertEquals(0, results.get(1).hit);
        assertArrayEquals(new int[] { 0, 1 }, shadow(tree, reaching, not));
    }

    @Test
    void theFaceEnteredIsRightCloseToAnEdgeOfTheCube() {
        edges(0);
    }

    @Test
    void theFaceEnteredIsRightCloseToAnEdgeSeventeenLevelsDown() {
        edges(17);
    }

    /** Rays that enter one voxel 6e-7 to 3e-6 after passing the other face of the edge. */
    private void edges(int depth) {
        var random = new Random(77 + depth);
        var tree = unit(depth == 0 ? new EsvoTestTree.Node(5) : chain(depth, 100_000));
        var voxel = tree.voxels.getFirst();
        var rays = new EsvoTestTree.Ray[4000];
        for (int i = 0; i < rays.length; i++) {
            rays[i] = EsvoTestTree.edgeRay(random, voxel);
        }

        var results = cast(tree, rays);

        var wrong = new ArrayList<String>();
        int compared = 0;
        for (int i = 0; i < rays.length; i++) {
            var expected = tree.cast(rays[i]);
            var normal = expected.normal();
            if (expected.ambiguous() || normal == null) {
                continue;
            }
            compared++;
            var result = results.get(i);
            if (result.hit != 1 || result.normalX != normal[0] || result.normalY != normal[1]
            || result.normalZ != normal[2]) {
                wrong.add(rays[i] + " expected " + normal[0] + "," + normal[1] + "," + normal[2] + " got "
                          + result.hit + ": " + result.normalX + "," + result.normalY + "," + result.normalZ);
            }
        }
        log.info("near an edge at depth {}: {} faces compared, {} wrong", depth, compared, wrong.size());
        assertTrue(wrong.isEmpty(), wrong.size() + " of " + compared + " faces wrong, first "
                                    + wrong.subList(0, Math.min(3, wrong.size())));
        assertTrue(compared > rays.length * 3 / 4, "compared " + compared);
    }

    @Test
    void theRayKernelHitsOnlyBetweenTMinAndTMax() {
        var tree = unit(new EsvoTestTree.Node(7));
        var rays = limits();

        var results = cast(tree, rays);

        assertArrayEquals(new int[] { 1, 0, 0, 1 }, results.stream().mapToInt(result -> result.hit).toArray());
        assertHit(results.get(0), 7, 2.0f);
        assertHit(results.get(3), 7, 2.5f);
        assertArrayEquals(new int[] { 0, 1, 1, 0 }, shadow(tree, rays));
    }

    @Test
    void theShadowRayIsOccludedByAVoxelDeepInTheTree() {
        var tree = unit(new EsvoTestTree.Node(0).child(7, new EsvoTestTree.Node(0).child(0, new EsvoTestTree.Node(9))));

        var visibility = shadow(tree, alongX(-1, 0.625f, 0.625f), alongX(-1, 0.125f, 0.125f),
                                new EsvoTestTree.Ray(-1, 0.625f, 0.625f, 1, 0, 0, 0, 1.25f));

        assertArrayEquals(new int[] { 0, 1, 1 }, visibility, "occluded, past it, and stopped short of it");
    }

    @Test
    void aNodeAtMaxDepthIsAVoxelWhateverIsBelowIt() {
        var internal = new EsvoTestTree.Node(4).child(7, new EsvoTestTree.Node(9));
        var tree = unit(new EsvoTestTree.Node(0).child(0, internal));
        var results = BufferUtils.createByteBuffer(ESVODataStructures.IntersectionResult.SIZE_BYTES);

        try (var program = program("")) {
            program.run("esvo_raycast", 1, 1, nodes(tree), rays(alongX(-1, 0.125f, 0.125f)), results,
                        params(tree, 1).toBuffer());
        }

        assertHit(ESVODataStructures.IntersectionResult.fromBuffer(results), 4, 1.0f);
    }

    /** Every voxel of a full tree is filled: the first leaf the traversal reaches must be the nearest one. */
    @Test
    void theOctantNearestTheRayIsTriedFirst() {
        var tree = unit(full(3, new int[] { 0 }));
        var rays = new ArrayList<EsvoTestTree.Ray>();
        for (int corner = 0; corner < 8; corner++) {
            float x = (corner & 1) == 0 ? -1 : 2;
            float y = (corner & 2) == 0 ? -1 : 2;
            float z = (corner & 4) == 0 ? -1 : 2;
            // towards a point of the voxel at that corner of the cube
            var to = new float[] { x < 0 ? 0.05f : 0.95f, y < 0 ? 0.06f : 0.94f, z < 0 ? 0.07f : 0.93f };
            float dx = to[0] - x, dy = to[1] - y, dz = to[2] - z;
            float norm = (float) Math.sqrt(dx * dx + dy * dy + dz * dz);
            rays.add(new EsvoTestTree.Ray(x, y, z, dx / norm, dy / norm, dz / norm, 0, 100));
        }

        var results = cast(tree, rays.toArray(new EsvoTestTree.Ray[0]));

        for (int i = 0; i < results.size(); i++) {
            assertEquals(tree.cast(rays.get(i)).value(), results.get(i).voxelValue, "ray " + i);
            assertEquals(4, results.get(i).iterations, "root, child, grandchild, voxel: ray " + i);
        }
    }

    @Test
    void depthOneTreesAnswerAsTheCpuDoes() {
        shallow(1, "esvo_raycast");
    }

    @Test
    void depthTwoTreesAnswerAsTheCpuDoes() {
        shallow(2, "esvo_raycast");
    }

    @Test
    void depthThreeTreesAnswerAsTheCpuDoes() {
        shallow(3, "esvo_raycast");
    }

    @Test
    void theBeamKernelAnswersAsTheCpuDoes() {
        shallow(3, "esvo_beam_raycast");
    }

    @Test
    void depthSixTreesAnswerAsTheCpuDoes() {
        deep(6);
    }

    @Test
    void depthTenTreesAnswerAsTheCpuDoes() {
        deep(10);
    }

    @Test
    void depthSeventeenTreesAnswerAsTheCpuDoes() {
        deep(17);
    }

    private void shallow(int depth, String kernel) {
        compare(kernel, depth, 6, 700, random -> EsvoTestTree.random(random, depth), EsvoTestTree::randomRay, 2);
    }

    /** Sparse trees, and rays aimed at their voxels: a ray at random would pass the small ones by. */
    private void deep(int depth) {
        compare("esvo_raycast", depth, 3, 1500, random -> EsvoTestTree.sparse(random, depth, 40),
                EsvoTestTree::aimedRay, 10);
    }

    /** Seeded trees and rays: hit or miss, voxel, node, t and the face entered; and the shadow kernel's visibility. */
    private void compare(String kernel, int depth, int trees, int raysPerTree,
                         Function<Random, EsvoTestTree.Node> grow,
                         BiFunction<EsvoTestTree, Random, EsvoTestTree.Ray> aim, int skippedPerCent) {
        var random = new Random(1000 + depth);
        var mismatches = new ArrayList<String>();
        int compared = 0, hits = 0, skipped = 0, normals = 0;
        try (var program = program("")) {
            for (int t = 0; t < trees; t++) {
                var root = grow.apply(random);
                var tree = t % 2 == 0 ? unit(root) : new EsvoTestTree(root, -2.0f, 1.0f, 3.0f, 4.0f);
                var rays = new EsvoTestTree.Ray[raysPerTree];
                for (int i = 0; i < rays.length; i++) {
                    rays[i] = aim.apply(tree, random);
                }
                var buffer = BufferUtils.createByteBuffer(rays.length * ESVODataStructures.IntersectionResult.SIZE_BYTES);
                var params = params(tree, 23).toBuffer();
                if (kernel.equals("esvo_beam_raycast")) {
                    program.run(kernel, rays.length, rays.length, nodes(tree), BufferUtils.createByteBuffer(4),
                                rays(rays), buffer, params);
                } else {
                    program.run(kernel, rays.length, rays.length, nodes(tree), rays(rays), buffer, params);
                }
                var visibility = BufferUtils.createByteBuffer(rays.length * Integer.BYTES);
                program.run("esvo_shadow_ray", rays.length, rays.length, nodes(tree), rays(rays), visibility, params);

                for (int i = 0; i < rays.length; i++) {
                    var result = ESVODataStructures.IntersectionResult.fromBuffer(buffer);
                    var expected = tree.cast(rays[i]);
                    if (expected.ambiguous()) {
                        skipped++;
                        continue;
                    }
                    compared++;
                    var where = "tree " + t + " " + rays[i] + ": expected " + expected + ", kernel hit " + result.hit;
                    if ((result.hit == 1) != expected.hit()) {
                        mismatches.add(where);
                    } else if (expected.hit()) {
                        hits++;
                        if (result.voxelValue != expected.value() || result.nodeIndex != expected.nodeIndex()
                        || Math.abs(result.t - expected.t()) > tree.tolerance(expected.t())) {
                            mismatches.add(where + " voxel " + result.voxelValue + " node " + result.nodeIndex
                                           + " t " + result.t);
                        }
                        var normal = expected.normal();
                        if (normal != null) {
                            normals++;
                            if (result.normalX != normal[0] || result.normalY != normal[1]
                            || result.normalZ != normal[2]) {
                                mismatches.add(where + " normal " + result.normalX + "," + result.normalY + ","
                                               + result.normalZ);
                            }
                        }
                    }
                    if (visibility.getInt(i * Integer.BYTES) != (expected.hit() ? 0 : 1)) {
                        mismatches.add(where + " shadow visibility " + visibility.getInt(i * Integer.BYTES));
                    }
                }
            }
        }
        log.info("{} depth {}: {} rays compared ({} hits, {} faces), {} left out as ambiguous, {} mismatches", kernel,
                 depth, compared, hits, normals, skipped, mismatches.size());
        assertTrue(mismatches.isEmpty(),
                   mismatches.size() + " mismatches in " + compared + " rays, first "
                   + mismatches.subList(0, Math.min(3, mismatches.size())));
        int all = trees * raysPerTree;
        assertTrue(skipped < all * skippedPerCent / 100, "left out " + skipped + " of " + all);
        assertTrue(hits > all / 5 && compared - hits > all / 10, hits + " hits of " + compared);
        assertTrue(normals > hits / 2, normals + " faces compared of " + hits + " hits");
    }

    private EsvoKernelProgram program(String probe) {
        var platform = realPlatforms().get(0).platformId();
        var devices = discoverDevices(platform, CL_DEVICE_TYPE_ALL);
        assumeDevice(!devices.isEmpty(), "no OpenCL device");
        return new EsvoKernelProgram(devices.get(0).deviceId(),
                                     KernelResourceLoader.loadKernel("kernels/esvo_raycast.cl") + probe);
    }

    private List<ESVODataStructures.IntersectionResult> cast(EsvoTestTree tree, EsvoTestTree.Ray... rays) {
        return cast(tree, params(tree, 23), rays);
    }

    private List<ESVODataStructures.IntersectionResult> cast(EsvoTestTree tree,
                                                             ESVODataStructures.TraversalParams params,
                                                             EsvoTestTree.Ray... rays) {
        var buffer = BufferUtils.createByteBuffer(rays.length * ESVODataStructures.IntersectionResult.SIZE_BYTES);
        try (var program = program("")) {
            program.run("esvo_raycast", rays.length, rays.length, nodes(tree), rays(rays), buffer, params.toBuffer());
        }
        var results = new ArrayList<ESVODataStructures.IntersectionResult>();
        for (int i = 0; i < rays.length; i++) {
            results.add(ESVODataStructures.IntersectionResult.fromBuffer(buffer));
        }
        return results;
    }

    private int[] shadow(EsvoTestTree tree, EsvoTestTree.Ray... rays) {
        return shadow(tree, params(tree, 23), rays);
    }

    private int[] shadow(EsvoTestTree tree, ESVODataStructures.TraversalParams params, EsvoTestTree.Ray... rays) {
        var buffer = BufferUtils.createByteBuffer(rays.length * Integer.BYTES);
        try (var program = program("")) {
            program.run("esvo_shadow_ray", rays.length, rays.length, nodes(tree), rays(rays), buffer,
                        params.toBuffer());
        }
        var visibility = new int[rays.length];
        buffer.asIntBuffer().get(visibility);
        return visibility;
    }

    private void assertIncomplete(EsvoTestTree tree, ESVODataStructures.TraversalParams params, EsvoTestTree.Ray ray,
                                  String why) {
        assertEquals(ESVODataStructures.IntersectionResult.INCOMPLETE, cast(tree, params, ray).getFirst().hit, why);
        assertArrayEquals(new int[] { 0 }, shadow(tree, params, ray), why + ": not visible");
    }

    /** One node a level down to a voxel of attributes 5, the nodes on the way carrying {@code internal}. */
    private static EsvoTestTree.Node chain(int depth, int internal) {
        var node = new EsvoTestTree.Node(5);
        for (int level = depth - 1; level >= 0; level--) {
            // octant 0 at the bottom keeps the voxel of a deep chain at the corner a float can still point into
            node = new EsvoTestTree.Node(internal).child(0, node);
        }
        return node;
    }

    private static void assertHit(ESVODataStructures.IntersectionResult result, int voxel, float t) {
        assertEquals(1, result.hit, "hit");
        assertEquals(voxel, result.voxelValue, "voxel");
        assertEquals(t, result.t, 1e-4f, "t");
    }

    private static EsvoTestTree unit(EsvoTestTree.Node root) {
        return new EsvoTestTree(root, 0.0f, 0.0f, 0.0f, 1.0f);
    }

    private static EsvoTestTree.Node full(int depth, int[] value) {
        if (depth == 0) {
            return new EsvoTestTree.Node(++value[0]);
        }
        var node = new EsvoTestTree.Node(0);
        for (int octant = 0; octant < 8; octant++) {
            node.child(octant, full(depth - 1, value));
        }
        return node;
    }

    private static EsvoTestTree.Ray alongX(float x, float y, float z) {
        return new EsvoTestTree.Ray(x, y, z, 1, 0, 0, 0, 100);
    }

    /** Against [0,1]^3, entered at t = 2 and left at t = 3: whole, tMax short of it, tMin past it, starting inside. */
    private static EsvoTestTree.Ray[] limits() {
        var bounds = new float[][] { { 0.0f, 100.0f }, { 0.0f, 1.5f }, { 3.5f, 100.0f }, { 2.5f, 100.0f } };
        var rays = new EsvoTestTree.Ray[bounds.length];
        for (int i = 0; i < rays.length; i++) {
            rays[i] = new EsvoTestTree.Ray(-2, 0.5f, 0.5f, 1, 0, 0, bounds[i][0], bounds[i][1]);
        }
        return rays;
    }

    private static ByteBuffer nodes(EsvoTestTree tree) {
        var buffer = BufferUtils.createByteBuffer(tree.nodes.length * ESVODataStructures.OctreeNode.SIZE_BYTES);
        for (var node : tree.nodes) {
            buffer.put(node.toBuffer());
        }
        return buffer.flip();
    }

    private static ByteBuffer rays(EsvoTestTree.Ray... rays) {
        var buffer = BufferUtils.createByteBuffer(rays.length * ESVODataStructures.Ray.SIZE_BYTES);
        for (var ray : rays) {
            buffer.put(ray.toHost().toBuffer());
        }
        return buffer.flip();
    }

    private static ESVODataStructures.TraversalParams params(int maxDepth) {
        var params = new ESVODataStructures.TraversalParams();
        params.maxDepth = maxDepth;
        params.maxIterations = 10_000;
        params.rootSize = 1.0f;
        return params;
    }

    private static ESVODataStructures.TraversalParams params(EsvoTestTree tree, int maxDepth) {
        var params = params(maxDepth);
        params.rootX = tree.rootX;
        params.rootY = tree.rootY;
        params.rootZ = tree.rootZ;
        params.rootSize = tree.rootSize;
        params.nodeCount = tree.nodes.length;
        return params;
    }
}
