// ESVO Ray Traversal OpenCL Kernel
// Port of GLSL compute shader for CI-compatible testing

// The structs a buffer holds are those of ESVODataStructures, byte for byte: four byte scalars only, no float3,
// which is sixteen bytes wide here.
//
// IntersectionResult.hit is 1 for a hit, 0 for a miss and ESVO_INCOMPLETE (-1) for a ray that could not be followed
// to its answer: maxIterations ran out, a node with children lay deeper than ESVO_MAX_LEVELS with maxDepth asking for
// more, or a node index was not below nodeCount. An incomplete result's other fields hold no answer, and
// esvo_shadow_ray does not call such a ray visible.
//
// For whoever builds the tree: a node cut off at maxDepth is read by its own attributes, like a leaf. An internal
// node left at attributes 0 then reads as empty, whatever is below it.

// ESVODataStructures.OctreeNode, 32 bytes
typedef struct {
    int childDescriptor;  // [valid(1)|childptr(14)|far(1)|childmask(8)|leafmask(8)]
    int contourData;      // [contour_ptr(24)|contour_mask(8)]
    float minValue;
    float maxValue;
    int attributes;       // 0 for an empty voxel
    int padding[3];
} OctreeNode;

// ESVODataStructures.Ray, 32 bytes
typedef struct {
    float originX, originY, originZ;
    float directionX, directionY, directionZ;
    float tMin;
    float tMax;
} Ray;

// ESVODataStructures.IntersectionResult, 32 bytes
typedef struct {
    int hit;
    float t;
    float normalX, normalY, normalZ;
    int voxelValue;
    int nodeIndex;
    int iterations;       // nodes visited
} IntersectionResult;

// ESVODataStructures.TraversalParams, 64 bytes
typedef struct {
    int maxDepth;         // a node this many levels below the root is a leaf
    int maxIterations;    // a ray that would visit more nodes is incomplete
    float epsilon;        // not read
    float rootSize;
    float rootX, rootY, rootZ;
    int beamOptimization; // not read
    int contourEnabled;   // not read
    int shadowRays;       // not read: esvo_shadow_ray is the any-hit traversal
    int nodeCount;        // nodes in the node buffer; with none, every ray is incomplete
    int padding[5];
} TraversalParams;

// The deepest tree traversed. A float runs out sooner for a root far from the origin: with a root of size 1, rays
// aimed through the centre of a voxel and of its neighbour were all answered rightly down to level 23 with the root at
// the origin, 22 at coordinate 1, 18 at 16, 12 at 1024 and 6 at 65536 (2000 rays a level, Apple OpenCL), and wrongly
// a level further down. Rays nearer a voxel's edges give out sooner. Keep the root near the origin.
#define ESVO_MAX_LEVELS 23

// IntersectionResult.hit of a ray whose traversal was cut short: neither a hit nor a miss
#define ESVO_INCOMPLETE -1

// A node on the path from the root, with the octants of it still to try
typedef struct {
    int nodeIndex;
    int next;             // how many octants have been tried
    float3 origin;        // minimum corner of the node's cell
} Frame;

// The stretch of the ray between the planes lo and hi of one axis, as (from, to)
float2 slab(float origin, float direction, float lo, float hi) {
    if (direction == 0.0f) {
        // parallel to the planes: all of the ray or none of it, both planes included
        return (origin >= lo && origin <= hi) ? (float2)(-INFINITY, INFINITY) : (float2)(INFINITY, -INFINITY);
    }
    float a = (lo - origin) / direction;
    float b = (hi - origin) / direction;
    return (float2)(fmin(a, b), fmax(a, b));
}

bool rayBoxIntersection(Ray ray, float3 boxMin, float3 boxMax,
                        float* tEntry, float* tExit) {
    float2 x = slab(ray.originX, ray.directionX, boxMin.x, boxMax.x);
    float2 y = slab(ray.originY, ray.directionY, boxMin.y, boxMax.y);
    float2 z = slab(ray.originZ, ray.directionZ, boxMin.z, boxMax.z);

    *tEntry = fmax(fmax(x.x, y.x), z.x);
    *tExit = fmin(fmin(x.y, y.y), z.y);

    // a hit only where the box's stretch of the ray overlaps the ray's own, tMin to tMax; a negative tMin reaches
    // behind the origin
    return *tEntry <= *tExit && fmax(*tEntry, ray.tMin) <= fmin(*tExit, ray.tMax);
}

// The filled leaf the ray reaches first between tMin and tMax; with anyHit, the first one the traversal comes to.
//
// A node with no child mask is a leaf, filled when attributes > 0. The children of a node are those of the child
// mask; they lie side by side from childptr, an index into nodes, in octant order. The leaf mask and the far flag
// are not read: there is no far pointer table among the arguments.
//
// Depth first, the octants of a node tried front to back: a ray crosses each middle plane of a cell once at most,
// from the near side to the far side, so trying octant k ^ flip for k = 0..7, flip having a bit for each axis the
// ray runs down, meets them in the order the ray does. The nearest hit is kept whatever the order, as a ray in a
// middle plane is in both halves at once.
IntersectionResult traverse(__global const OctreeNode* nodes, Ray ray, TraversalParams params, bool anyHit) {
    IntersectionResult result = { 0, FLT_MAX, 0.0f, 0.0f, 0.0f, 0, -1, 0 };
    bool incomplete = false;

    if (params.nodeCount <= 0) {
        result.hit = ESVO_INCOMPLETE;
        return result;
    }

    float3 rootOrigin = (float3)(params.rootX, params.rootY, params.rootZ);
    float tEntry, tExit;
    if (!rayBoxIntersection(ray, rootOrigin, rootOrigin + params.rootSize, &tEntry, &tExit)) {
        return result;
    }

    int flip = (ray.directionX < 0.0f ? 1 : 0) | (ray.directionY < 0.0f ? 2 : 0) | (ray.directionZ < 0.0f ? 4 : 0);
    int maxLevel = min(params.maxDepth, ESVO_MAX_LEVELS);

    Frame stack[ESVO_MAX_LEVELS];
    int depth = 0;        // frames on the stack, and so the level of the node about to be visited

    // the node to visit: the root first
    bool visit = true;
    int nodeIndex = 0;
    float3 nodeOrigin = rootOrigin;
    float nodeEntry = tEntry;

    while (true) {
        if (visit) {
            visit = false;
            if (result.iterations >= params.maxIterations || nodeIndex >= params.nodeCount) {
                incomplete = true;
                break;
            }
            result.iterations++;
            OctreeNode node = nodes[nodeIndex];

            bool hasChildren = ((node.childDescriptor >> 8) & 0xFF) != 0;
            // children the stack has no room for, though the caller asked for them
            incomplete = incomplete || (hasChildren && depth >= ESVO_MAX_LEVELS && params.maxDepth > ESVO_MAX_LEVELS);
            if (!hasChildren || depth >= maxLevel) {
                float t = fmax(nodeEntry, ray.tMin);
                if (node.attributes > 0 && t < result.t) {
                    result.hit = 1;
                    result.t = t;
                    result.nodeIndex = nodeIndex;
                    result.voxelValue = node.attributes;

                    // the face entered: the plane pair whose entry is last, never a face the ray leaves by
                    float size = params.rootSize / (float)(1 << depth);
                    float3 hi = nodeOrigin + size;
                    float nx = slab(ray.originX, ray.directionX, nodeOrigin.x, hi.x).x;
                    float ny = slab(ray.originY, ray.directionY, nodeOrigin.y, hi.y).x;
                    float nz = slab(ray.originZ, ray.directionZ, nodeOrigin.z, hi.z).x;
                    bool onX = nx >= ny && nx >= nz;
                    bool onY = !onX && ny >= nz;
                    result.normalX = onX ? -sign(ray.directionX) : 0.0f;
                    result.normalY = onY ? -sign(ray.directionY) : 0.0f;
                    result.normalZ = !onX && !onY ? -sign(ray.directionZ) : 0.0f;

                    if (anyHit) {
                        break;
                    }
                }
            } else {
                // depth < maxLevel, so there is room
                stack[depth].nodeIndex = nodeIndex;
                stack[depth].next = 0;
                stack[depth].origin = nodeOrigin;
                depth++;
            }
        }

        if (depth == 0) {
            break;
        }

        int top = depth - 1;
        if (stack[top].next == 8) {
            depth--;
            continue;
        }
        int octant = stack[top].next ^ flip;
        stack[top].next++;

        int descriptor = nodes[stack[top].nodeIndex].childDescriptor;
        int childMask = (descriptor >> 8) & 0xFF;
        if (!(childMask & (1 << octant))) {
            continue;
        }

        float childSize = params.rootSize / (float)(1 << depth); // the size of a child of the top node
        float3 childOrigin = stack[top].origin + childSize * (float3)((octant & 1) ? 1.0f : 0.0f,
                                                                 (octant & 2) ? 1.0f : 0.0f,
                                                                 (octant & 4) ? 1.0f : 0.0f);
        float childEntry, childExit;
        if (rayBoxIntersection(ray, childOrigin, childOrigin + childSize, &childEntry, &childExit)
            && fmax(childEntry, ray.tMin) < result.t) {
            // CUDA reference sparse indexing: child_ptr + popcount(child_mask & ((1 << octant) - 1))
            nodeIndex = ((descriptor >> 17) & 0x3FFF) + popcount(childMask & ((1 << octant) - 1));
            nodeOrigin = childOrigin;
            nodeEntry = childEntry;
            visit = true;
        }
    }

    if (incomplete) {
        result.hit = ESVO_INCOMPLETE;
    }
    return result;
}

// Main ray traversal kernel: the nearest hit
__kernel void esvo_raycast(
    __global const OctreeNode* nodes,
    __global const Ray* rays,
    __global IntersectionResult* results,
    __constant TraversalParams* params,
    const int numRays)
{
    int rayId = get_global_id(0);
    if (rayId >= numRays) return;

    results[rayId] = traverse(nodes, rays[rayId], *params, false);
}

// Beam optimization kernel (simplified version)
__kernel void esvo_beam_raycast(
    __global const OctreeNode* nodes,
    __global const float* contourData,
    __global const Ray* rays,
    __global IntersectionResult* results,
    __constant TraversalParams* params,
    const int numRays)
{
    int rayId = get_global_id(0);
    if (rayId >= numRays) return;

    // For CI testing, fall back to standard traversal
    // Full beam optimization would require additional data structures
    results[rayId] = traverse(nodes, rays[rayId], *params, false);
}

// Shadow ray kernel (binary visibility: stops at the first filled leaf)
__kernel void esvo_shadow_ray(
    __global const OctreeNode* nodes,
    __global const Ray* rays,
    __global int* visibility,  // 1 = visible, 0 = occluded
    __constant TraversalParams* params,
    const int numRays)
{
    int rayId = get_global_id(0);
    if (rayId >= numRays) return;

    visibility[rayId] = traverse(nodes, rays[rayId], *params, true).hit == 0 ? 1 : 0;
}
