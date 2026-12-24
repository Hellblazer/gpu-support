#include <metal_stdlib>
using namespace metal;

// Each ray against one box. Ray and IntersectionResult are those of ESVODataStructures, byte for byte: four byte
// scalars, 32 bytes. Box is the two corners, each a float3 and so sixteen bytes; no Java type describes it.
struct Ray {
    float originX, originY, originZ;
    float directionX, directionY, directionZ;
    float tMin;
    float tMax;
};

struct Box {
    float3 min;
    float3 max;
};

struct IntersectionResult {
    int hit;
    float t;
    float normalX, normalY, normalZ;
    int voxelValue;       // not used: a box has none
    int nodeIndex;        // the box hit, 0, or -1
    int iterations;
};

// The stretch of the ray between the planes lo and hi of one axis; false for a ray parallel to them and outside. No
// infinities: the shader is built with fast math.
bool slab(float origin, float direction, float lo, float hi, thread float& from, thread float& to) {
    if (direction == 0.0) {
        from = -FLT_MAX;
        to = FLT_MAX;
        return origin >= lo && origin <= hi;
    }
    float a = (lo - origin) / direction;
    float b = (hi - origin) / direction;
    from = min(a, b);
    to = max(a, b);
    return true;
}

kernel void ray_traversal(
    device Ray* rays [[buffer(0)]],
    device Box* boxes [[buffer(1)]],
    device IntersectionResult* results [[buffer(2)]],
    uint id [[thread_position_in_grid]])
{
    Ray ray = rays[id];
    Box box = boxes[0]; // Test against single box

    float fromX, fromY, fromZ, toX, toY, toZ;
    bool inX = slab(ray.originX, ray.directionX, box.min.x, box.max.x, fromX, toX);
    bool inY = slab(ray.originY, ray.directionY, box.min.y, box.max.y, fromY, toY);
    bool inZ = slab(ray.originZ, ray.directionZ, box.min.z, box.max.z, fromZ, toZ);
    float tEntry = max(max(fromX, fromY), fromZ);
    float tExit = min(min(toX, toY), toZ);

    IntersectionResult result = { 0, 1e30, 0.0, 0.0, 0.0, 0, -1, 1 };
    // a hit only where the box's stretch of the ray overlaps the ray's own, tMin to tMax; a negative tMin reaches
    // behind the origin
    if (inX && inY && inZ && max(tEntry, ray.tMin) <= min(tExit, ray.tMax)) {
        result.hit = 1;
        result.t = max(tEntry, ray.tMin);
        result.nodeIndex = 0;
        // the face entered: the pair of planes whose entry is last
        bool onX = fromX >= fromY && fromX >= fromZ;
        bool onY = !onX && fromY >= fromZ;
        if (onX) {
            result.normalX = -sign(ray.directionX);
        } else if (onY) {
            result.normalY = -sign(ray.directionY);
        } else {
            result.normalZ = -sign(ray.directionZ);
        }
    }
    results[id] = result;
}
