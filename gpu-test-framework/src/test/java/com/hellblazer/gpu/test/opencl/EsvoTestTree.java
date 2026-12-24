package com.hellblazer.luciferase.gpu.test.opencl;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

/**
 * A small octree for the tests of {@code kernels/esvo_raycast.cl}, and the CPU answer to a ray through it: every
 * filled leaf box is tested on its own, with no traversal. Octant {@code i} of a node is its upper half in x when bit
 * 0 of {@code i} is set, in y for bit 1, in z for bit 2.
 */
final class EsvoTestTree {

    /** A node: an internal one has at least one child. */
    static final class Node {
        int attributes;
        int leafDescriptor;                  // the descriptor written for a node with no child
        final Node[] children = new Node[8];

        Node(int attributes) {
            this.attributes = attributes;
        }

        Node child(int octant, Node child) {
            children[octant] = child;
            return this;
        }

        boolean isLeaf() {
            for (var child : children) {
                if (child != null) {
                    return false;
                }
            }
            return true;
        }
    }

    record Voxel(double x, double y, double z, double size, int value, int nodeIndex) {
    }

    record Ray(float ox, float oy, float oz, float dx, float dy, float dz, float tMin, float tMax) {
        ESVODataStructures.Ray toHost() {
            var ray = new ESVODataStructures.Ray();
            ray.originX = ox;
            ray.originY = oy;
            ray.originZ = oz;
            ray.directionX = dx;
            ray.directionY = dy;
            ray.directionZ = dz;
            ray.tMin = tMin;
            ray.tMax = tMax;
            return ray;
        }
    }

    /**
     * @param ambiguous the answer turns on a distance under {@link #tolerance}
     * @param normal    the face the ray's line enters the voxel by, or {@code null} where it enters so near an edge
     *                  that a float cannot tell which face comes last
     */
    record Answer(boolean hit, int value, int nodeIndex, double t, float[] normal, boolean ambiguous) {
    }

    final float                        rootX;
    final float                        rootY;
    final float                        rootZ;
    final float                        rootSize;
    final ESVODataStructures.OctreeNode[] nodes;
    final List<Voxel>                  voxels = new ArrayList<>();

    /**
     * Lays the tree out breadth first, the children of a node side by side. The descriptor of an internal node is
     * valid (bit 31), the index of its first child (bits 17-30), the child mask (bits 8-15) and the leaf mask (bits
     * 0-7).
     */
    EsvoTestTree(Node root, float rootX, float rootY, float rootZ, float rootSize) {
        this.rootX = rootX;
        this.rootY = rootY;
        this.rootZ = rootZ;
        this.rootSize = rootSize;
        var order = new ArrayList<Node>();
        order.add(root);
        var out = new ArrayList<ESVODataStructures.OctreeNode>();
        for (int i = 0; i < order.size(); i++) {
            var node = order.get(i);
            var host = new ESVODataStructures.OctreeNode();
            host.attributes = node.attributes;
            if (node.isLeaf()) {
                host.childDescriptor = node.leafDescriptor;
            } else {
                int first = order.size();
                int childMask = 0;
                int leafMask = 0;
                for (int octant = 0; octant < 8; octant++) {
                    var child = node.children[octant];
                    if (child != null) {
                        childMask |= 1 << octant;
                        leafMask |= child.isLeaf() ? 1 << octant : 0;
                        order.add(child);
                    }
                }
                host.childDescriptor = 0x80000000 | first << 17 | childMask << 8 | leafMask;
            }
            out.add(host);
        }
        nodes = out.toArray(new ESVODataStructures.OctreeNode[0]);
        collect(root, order, rootX, rootY, rootZ, rootSize);
    }

    private void collect(Node node, List<Node> order, double x, double y, double z, double size) {
        if (node.isLeaf()) {
            if (node.attributes > 0) {
                voxels.add(new Voxel(x, y, z, size, node.attributes, order.indexOf(node)));
            }
            return;
        }
        double half = size / 2;
        for (int octant = 0; octant < 8; octant++) {
            if (node.children[octant] != null) {
                collect(node.children[octant], order, x + ((octant & 1) != 0 ? half : 0),
                        y + ((octant & 2) != 0 ? half : 0), z + ((octant & 4) != 0 ? half : 0), half);
            }
        }
    }

    /**
     * A random tree of exactly {@code depth} levels below the root, with internal and leaf children. Every filled
     * leaf has its own attributes value; internal nodes carry one too, which must never be reported.
     */
    static Node random(Random random, int depth) {
        var value = new int[] { 0 };
        var root = grow(random, 0, depth, value, true);
        root.attributes = 0;
        return root;
    }

    private static Node grow(Random random, int level, int depth, int[] value, boolean mustReachDepth) {
        if (level == depth || (level > 0 && !mustReachDepth && random.nextBoolean())) {
            var leaf = new Node(random.nextInt(3) == 0 ? 0 : ++value[0]);
            leaf.leafDescriptor = random.nextBoolean() ? 0 : 0xFF; // a builder marks its voxels with the leaf mask
            return leaf;
        }
        var node = new Node(100_000);
        int deep = random.nextInt(8);
        for (int octant = 0; octant < 8; octant++) {
            if (octant == deep || random.nextInt(5) < 2) {
                node.child(octant, grow(random, level + 1, depth, value, mustReachDepth && octant == deep));
            }
        }
        return node;
    }

    /**
     * A tree of {@code depth} levels that a brute force can still walk: {@code paths} random paths to that depth, and
     * here and there a leaf beside them.
     */
    static Node sparse(Random random, int depth, int paths) {
        var value = new int[] { 0 };
        var root = new Node(0);
        for (int path = 0; path < paths; path++) {
            var node = root;
            for (int level = 1; level <= depth; level++) {
                int octant = random.nextInt(8);
                var child = node.children[octant];
                if (child == null) {
                    child = level == depth ? leaf(random, value) : new Node(100_000);
                    node.child(octant, child);
                }
                node = child;
            }
        }
        sprinkle(random, root, 0, value);
        return root;
    }

    private static Node leaf(Random random, int[] value) {
        var leaf = new Node(random.nextInt(4) == 0 ? 0 : ++value[0]);
        leaf.leafDescriptor = random.nextBoolean() ? 0 : 0xFF;
        return leaf;
    }

    private static void sprinkle(Random random, Node node, int level, int[] value) {
        if (node.isLeaf()) {
            return;
        }
        for (var child : node.children) {
            if (child != null) {
                sprinkle(random, child, level + 1, value);
            }
        }
        for (int octant = 0; level >= 3 && octant < 8; octant++) {
            if (node.children[octant] == null && random.nextInt(12) == 0) {
                node.child(octant, leaf(random, value));
            }
        }
    }

    /** A seeded ray through a point in or just around one of the voxels, however small that is. */
    Ray aimedRay(Random random) {
        var voxel = voxels.get(random.nextInt(voxels.size()));
        double[] low = { voxel.x, voxel.y, voxel.z };
        var target = new double[3];
        var direction = new double[3];
        for (int i = 0; i < 3; i++) {
            target[i] = low[i] + (2 * random.nextDouble() - 0.5) * voxel.size;
            direction[i] = random.nextGaussian();
        }
        normalise(direction);
        double away = rootSize * (0.2 + 1.8 * random.nextDouble());
        int limit = random.nextInt(8);
        float tMin = limit == 0 ? (float) (-2 * away) : limit == 1 ? (float) (random.nextDouble() * 1.1 * away) : 0.0f;
        float tMax = limit == 2 ? (float) ((0.9 + 0.2 * random.nextDouble()) * away) : 1000.0f;
        return ray(target, direction, away, tMin, tMax);
    }

    /**
     * A seeded ray that enters {@code voxel} by one face just inside one of its edges: the other face of that edge is
     * passed between 6e-7 and 3e-6 earlier along the ray, and at a slant, so that the point of entry is closer to the
     * edge than that, down to where a float cannot say which of the two faces it is nearer.
     */
    static Ray edgeRay(Random random, Voxel voxel) {
        double[] low = { voxel.x, voxel.y, voxel.z };
        int face = random.nextInt(3);
        int edge = (face + 1 + random.nextInt(2)) % 3;
        var direction = new double[3];
        for (int i = 0; i < 3; i++) {
            double size = i == edge ? 0.02 + 0.2 * random.nextDouble() : 0.3 + random.nextDouble();
            direction[i] = (random.nextBoolean() ? 1 : -1) * size;
        }
        normalise(direction);
        double margin = 6e-7 + 2.4e-6 * random.nextDouble();
        var target = new double[3];
        for (int i = 0; i < 3; i++) {
            double entryPlane = direction[i] > 0 ? low[i] : low[i] + voxel.size;
            double inwards = i == face ? 0
                             : i == edge ? margin * Math.abs(direction[i])
                             : voxel.size * (0.3 + 0.4 * random.nextDouble());
            target[i] = entryPlane + Math.signum(direction[i]) * inwards;
        }
        return ray(target, direction, 0.3 + 1.4 * random.nextDouble(), 0.0f, 100.0f);
    }

    private static void normalise(double[] direction) {
        double length = Math.sqrt(direction[0] * direction[0] + direction[1] * direction[1]
                                  + direction[2] * direction[2]);
        for (int i = 0; i < 3; i++) {
            direction[i] /= length;
        }
    }

    /** The ray that passes through {@code target} at t = {@code away}. */
    private static Ray ray(double[] target, double[] direction, double away, float tMin, float tMax) {
        return new Ray((float) (target[0] - away * direction[0]), (float) (target[1] - away * direction[1]),
                       (float) (target[2] - away * direction[2]), (float) direction[0], (float) direction[1],
                       (float) direction[2], tMin, tMax);
    }

    /** How near two distances along a ray may be before a float cannot be relied on to order them. */
    double tolerance(double t) {
        double extent = Math.max(Math.abs(rootX), Math.max(Math.abs(rootY), Math.abs(rootZ))) + rootSize;
        return 4 * Math.ulp((float) Math.max(Math.abs(t), extent));
    }

    /** A seeded ray: from outside or inside the root, some parallel to an axis or a plane, some cut by tMin or tMax. */
    Ray randomRay(Random random) {
        double[] centre = { rootX + rootSize / 2, rootY + rootSize / 2, rootZ + rootSize / 2 };
        double[] low = { rootX, rootY, rootZ };
        var origin = new double[3];
        var target = new double[3];
        var direction = new double[3];
        boolean inside = random.nextInt(4) == 0;
        var away = new double[3];
        double length = 0;
        for (int i = 0; i < 3; i++) {
            away[i] = random.nextGaussian();
            length += away[i] * away[i];
        }
        for (int i = 0; i < 3; i++) {
            origin[i] = inside ? low[i] + random.nextDouble() * rootSize
                               : centre[i] + away[i] / Math.sqrt(length) * 2 * rootSize;
            target[i] = low[i] + random.nextDouble() * rootSize;
            direction[i] = target[i] - origin[i];
        }
        int parallel = random.nextInt(10); // 0: along one axis; 1: in one plane
        if (parallel < 2) {
            int keep = random.nextInt(3);
            for (int i = 0; i < 3; i++) {
                if (parallel == 0 ? i != keep : i == keep) {
                    direction[i] = 0;
                    origin[i] = target[i];
                }
            }
        }
        double norm = Math.sqrt(direction[0] * direction[0] + direction[1] * direction[1]
                                + direction[2] * direction[2]);
        int from = random.nextInt(8);
        float tMin = from < 2 ? (float) (random.nextDouble() * 3 * rootSize)
                              : from == 2 ? (float) (-random.nextDouble() * 3 * rootSize) : 0.0f;
        float tMax = random.nextInt(4) == 0 ? (float) (random.nextDouble() * 3 * rootSize) : 1000.0f;
        return new Ray((float) origin[0], (float) origin[1], (float) origin[2], (float) (direction[0] / norm),
                       (float) (direction[1] / norm), (float) (direction[2] / norm), tMin, tMax);
    }

    /** The nearest filled leaf box the ray is inside at some t in [tMin, tMax], t being where that begins. */
    Answer cast(Ray ray) {
        double[] o = { ray.ox, ray.oy, ray.oz };
        double[] d = { ray.dx, ray.dy, ray.dz };
        Voxel best = null;
        double bestT = Double.POSITIVE_INFINITY;
        double second = Double.POSITIVE_INFINITY;
        float[] bestNormal = null;
        boolean ambiguous = false;
        for (var voxel : voxels) {
            double[] low = { voxel.x, voxel.y, voxel.z };
            double entry = Double.NEGATIVE_INFINITY;
            double nextEntry = Double.NEGATIVE_INFINITY;
            double exit = Double.POSITIVE_INFINITY;
            int face = -1;
            boolean outside = false;
            for (int i = 0; i < 3; i++) {
                double high = low[i] + voxel.size;
                if (d[i] == 0) {
                    outside |= o[i] < low[i] || o[i] > high;
                    ambiguous |= Math.abs(o[i] - low[i]) < tolerance(0) || Math.abs(o[i] - high) < tolerance(0);
                    continue;
                }
                double near = Math.min((low[i] - o[i]) / d[i], (high - o[i]) / d[i]);
                double far = Math.max((low[i] - o[i]) / d[i], (high - o[i]) / d[i]);
                if (near > entry) {
                    nextEntry = entry;
                    entry = near;
                    face = i;
                } else {
                    nextEntry = Math.max(nextEntry, near);
                }
                exit = Math.min(exit, far);
            }
            if (outside) {
                continue;
            }
            double from = Math.max(entry, ray.tMin);
            double to = Math.min(exit, ray.tMax);
            ambiguous |= Math.abs(to - from) < tolerance(from);
            if (from > to) {
                continue;
            }
            if (from < bestT) {
                second = bestT;
                bestT = from;
                best = voxel;
                bestNormal = null;
                if (face >= 0 && entry - nextEntry > 4 * Math.ulp((float) Math.max(1, Math.abs(entry)))) {
                    bestNormal = new float[3];
                    bestNormal[face] = d[face] > 0 ? -1.0f : 1.0f;
                }
            } else {
                second = Math.min(second, from);
            }
        }
        if (best == null) {
            return new Answer(false, 0, -1, Double.NaN, null, ambiguous);
        }
        return new Answer(true, best.value, best.nodeIndex, bestT, bestNormal, ambiguous || second - bestT < tolerance(bestT));
    }
}
