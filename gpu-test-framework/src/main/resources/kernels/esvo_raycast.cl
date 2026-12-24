// ESVO Ray Traversal OpenCL Kernel
// Port of GLSL compute shader for CI-compatible testing

// The structs a buffer holds are those of ESVODataStructures, byte for byte: four byte scalars only, no float3,
// which is sixteen bytes wide here.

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
    int maxIterations;    // a ray that would visit more nodes reports what it has found by then
    float epsilon;        // not read
    float rootSize;
    float rootX, rootY, rootZ;
    int beamOptimization; // not read
    int contourEnabled;   // not read
    int shadowRays;       // not read: esvo_shadow_ray is the any-hit traversal
    int padding[6];
} TraversalParams;

// The deepest tree traversed: a float cannot tell the cells of a deeper one apart
#define ESVO_MAX_LEVELS 23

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

    // a hit only where the box's stretch of the ray overlaps the ray's own, tMin to tMax
    return *tEntry <= *tExit && *tExit >= 0.0f && fmax(*tEntry, ray.tMin) <= fmin(*tExit, ray.tMax);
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
            if (result.iterations >= params.maxIterations) {
                break;
            }
            result.iterations++;
            OctreeNode node = nodes[nodeIndex];

            if (((node.childDescriptor >> 8) & 0xFF) == 0 || depth >= maxLevel) {
                float t = fmax(nodeEntry, ray.tMin);
                if (node.attributes > 0 && t < result.t) {
                    result.hit = 1;
                    result.t = t;
                    result.nodeIndex = nodeIndex;
                    result.voxelValue = node.attributes;

                    // the normal of the face the hit point is nearest to
                    float size = params.rootSize / (float)(1 << depth);
                    float3 hitPoint = (float3)(ray.originX, ray.originY, ray.originZ)
                                      + (float3)(ray.directionX, ray.directionY, ray.directionZ) * t;
                    float3 offset = hitPoint - (nodeOrigin + size * 0.5f);
                    float3 a = fabs(offset);
                    result.normalX = a.x > a.y && a.x > a.z ? sign(offset.x) : 0.0f;
                    result.normalY = !(a.x > a.y && a.x > a.z) && a.y > a.z ? sign(offset.y) : 0.0f;
                    result.normalZ = !(a.x > a.y && a.x > a.z) && !(a.y > a.z) ? sign(offset.z) : 0.0f;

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

    visibility[rayId] = traverse(nodes, rays[rayId], *params, true).hit ? 0 : 1;
}
