package com.hellblazer.luciferase.gpu.test.opencl;

import com.hellblazer.luciferase.resource.ProgramSource;
import com.hellblazer.luciferase.resource.opencl.CLBuildLog;
import org.lwjgl.BufferUtils;
import org.lwjgl.PointerBuffer;
import org.lwjgl.opencl.CL10;
import org.lwjgl.system.MemoryStack;

import java.nio.ByteBuffer;
import java.nio.FloatBuffer;
import java.nio.IntBuffer;

/**
 * OpenCL data structures for ESVO (Efficient Sparse Voxel Octrees) testing.
 * Provides host-side representations that match GPU memory layout.
 */
public class ESVODataStructures {

    /**
     * Octree node structure matching GPU layout: {@code OctreeNode} of {@code kernels/esvo_raycast.cl}.
     * Size: 32 bytes (aligned)
     * <p>
     * {@link #childDescriptor} of a node with children holds the leaf mask in bits 0-7, the child mask in bits 8-15
     * (bit {@code i} for the octant that is the upper half in x when {@code i & 1}, in y when {@code i & 2}, in z when
     * {@code i & 4}), a far flag in bit 16 (that kernel has no far pointer table and ignores it), the index in the
     * node array of the first child in bits 17-30, and a valid flag in bit 31. The children that exist lie side by
     * side from that index, in octant order. A node with no child mask is a leaf, filled when
     * {@link #attributes} is greater than zero.
     * <p>
     * A node cut off at {@link TraversalParams#maxDepth} is read by its own {@link #attributes}, like a leaf: an
     * internal node left at 0 then reads as empty, whatever is below it.
     */
    public static class OctreeNode {
        public int childDescriptor;    // 4 bytes: child pointer and validity mask
        public int contourPointer;     // 4 bytes: pointer to contour data
        public float minValue;          // 4 bytes: minimum voxel value
        public float maxValue;          // 4 bytes: maximum voxel value
        public int attributes;          // 4 bytes: node attributes and flags
        public int padding1;            // 4 bytes: alignment padding
        public int padding2;            // 4 bytes: alignment padding
        public int padding3;            // 4 bytes: alignment padding
        
        public static final int SIZE_BYTES = 32;
        
        public ByteBuffer toBuffer() {
            ByteBuffer buffer = org.lwjgl.BufferUtils.createByteBuffer(SIZE_BYTES);
            buffer.putInt(childDescriptor);
            buffer.putInt(contourPointer);
            buffer.putFloat(minValue);
            buffer.putFloat(maxValue);
            buffer.putInt(attributes);
            buffer.putInt(padding1);
            buffer.putInt(padding2);
            buffer.putInt(padding3);
            buffer.flip();
            return buffer;
        }
        
        public static OctreeNode fromBuffer(ByteBuffer buffer) {
            OctreeNode node = new OctreeNode();
            node.childDescriptor = buffer.getInt();
            node.contourPointer = buffer.getInt();
            node.minValue = buffer.getFloat();
            node.maxValue = buffer.getFloat();
            node.attributes = buffer.getInt();
            node.padding1 = buffer.getInt();
            node.padding2 = buffer.getInt();
            node.padding3 = buffer.getInt();
            return node;
        }
    }
    
    /**
     * Ray structure for GPU ray traversal: {@code Ray} of {@code kernels/esvo_raycast.cl}, eight packed floats.
     * Size: 32 bytes
     */
    public static class Ray {
        public float originX, originY, originZ;        // 12 bytes: ray origin
        public float directionX, directionY, directionZ; // 12 bytes: ray direction (normalized)
        public float tMin;                              // 4 bytes: minimum t parameter
        public float tMax;                              // 4 bytes: maximum t parameter
        
        public static final int SIZE_BYTES = 32;
        
        public ByteBuffer toBuffer() {
            ByteBuffer buffer = org.lwjgl.BufferUtils.createByteBuffer(SIZE_BYTES);
            buffer.putFloat(originX);
            buffer.putFloat(originY);
            buffer.putFloat(originZ);
            buffer.putFloat(directionX);
            buffer.putFloat(directionY);
            buffer.putFloat(directionZ);
            buffer.putFloat(tMin);
            buffer.putFloat(tMax);
            buffer.flip();
            return buffer;
        }
        
        public static Ray fromBuffer(ByteBuffer buffer) {
            Ray ray = new Ray();
            ray.originX = buffer.getFloat();
            ray.originY = buffer.getFloat();
            ray.originZ = buffer.getFloat();
            ray.directionX = buffer.getFloat();
            ray.directionY = buffer.getFloat();
            ray.directionZ = buffer.getFloat();
            ray.tMin = buffer.getFloat();
            ray.tMax = buffer.getFloat();
            return ray;
        }
    }
    
    /**
     * Traversal stack entry for ray-octree intersection.
     * Size: 16 bytes (aligned)
     * <p>
     * {@code kernels/esvo_raycast.cl} keeps its own stack in private memory and does not read this.
     */
    public static class StackEntry {
        public int nodeIndex;           // 4 bytes: index of octree node
        public float tEntry;            // 4 bytes: ray parameter at entry
        public float tExit;             // 4 bytes: ray parameter at exit
        public int level;               // 4 bytes: octree level (0 = root)
        
        public static final int SIZE_BYTES = 16;
        
        public ByteBuffer toBuffer() {
            ByteBuffer buffer = org.lwjgl.BufferUtils.createByteBuffer(SIZE_BYTES);
            buffer.putInt(nodeIndex);
            buffer.putFloat(tEntry);
            buffer.putFloat(tExit);
            buffer.putInt(level);
            buffer.flip();
            return buffer;
        }
    }
    
    /**
     * Intersection result from ray traversal: {@code IntersectionResult} of {@code kernels/esvo_raycast.cl}, eight
     * packed four byte values.
     * Size: 32 bytes
     * <p>
     * {@link #hit} has three values: compare it with 1, not with 0.
     */
    public static class IntersectionResult {
        public int hit;                 // 4 bytes: 1 if hit, 0 if miss, INCOMPLETE if neither
        public float t;                 // 4 bytes: ray parameter at intersection
        public float normalX, normalY, normalZ; // 12 bytes: surface normal
        public int voxelValue;          // 4 bytes: voxel data at intersection
        public int nodeIndex;           // 4 bytes: index of intersected node
        public int iterations;          // 4 bytes: number of traversal iterations
        
        public static final int SIZE_BYTES = 32;

        /** {@link #hit} of a ray that could not be followed to its answer: neither a hit nor a miss. */
        public static final int INCOMPLETE = -1;
        
        public static IntersectionResult fromBuffer(ByteBuffer buffer) {
            IntersectionResult result = new IntersectionResult();
            result.hit = buffer.getInt();
            result.t = buffer.getFloat();
            result.normalX = buffer.getFloat();
            result.normalY = buffer.getFloat();
            result.normalZ = buffer.getFloat();
            result.voxelValue = buffer.getInt();
            result.nodeIndex = buffer.getInt();
            result.iterations = buffer.getInt();
            return result;
        }
        
        public ByteBuffer toBuffer() {
            ByteBuffer buffer = org.lwjgl.BufferUtils.createByteBuffer(SIZE_BYTES);
            buffer.putInt(hit);
            buffer.putFloat(t);
            buffer.putFloat(normalX);
            buffer.putFloat(normalY);
            buffer.putFloat(normalZ);
            buffer.putInt(voxelValue);
            buffer.putInt(nodeIndex);
            buffer.putInt(iterations);
            buffer.flip();
            return buffer;
        }
    }
    
    /**
     * Contour data for beam optimization.
     * Size: 64 bytes (aligned)
     */
    public static class ContourData {
        public float[] vertices = new float[12];  // 48 bytes: 4 vertices * 3 components
        public int flags;                         // 4 bytes: contour flags
        public int material;                      // 4 bytes: material index
        public int padding1;                      // 4 bytes: alignment
        public int padding2;                      // 4 bytes: alignment
        
        public static final int SIZE_BYTES = 64;
        
        public ByteBuffer toBuffer() {
            ByteBuffer buffer = org.lwjgl.BufferUtils.createByteBuffer(SIZE_BYTES);
            for (float v : vertices) {
                buffer.putFloat(v);
            }
            buffer.putInt(flags);
            buffer.putInt(material);
            buffer.putInt(padding1);
            buffer.putInt(padding2);
            buffer.flip();
            return buffer;
        }
    }
    
    /**
     * Global parameters for ESVO traversal: {@code TraversalParams} of {@code kernels/esvo_raycast.cl}.
     * Size: 64 bytes
     * <p>
     * That kernel reads {@link #maxDepth}, {@link #maxIterations}, {@link #rootSize}, the root origin and
     * {@link #nodeCount}; it reads no other field. Its {@code esvo_shadow_ray} is the any-hit traversal, whatever
     * {@link #shadowRays} says.
     * <p>
     * A new instance describes the unit cube at the origin, 23 levels deep, but holds no node count: set
     * {@link #nodeCount} to the length of the node buffer, or every ray is {@link IntersectionResult#INCOMPLETE}.
     * <p>
     * Keep the root near the origin: the depth a float resolves falls by one level each time the root's coordinates
     * double past 1 (all 23 levels at the origin, 12 at coordinate 1024, for a root of size 1).
     */
    public static class TraversalParams {
        public int maxDepth = 23;       // 4 bytes: maximum octree depth; the kernel's stack holds 23 levels
        // 4 bytes: nodes a ray may visit. The default is past the 16,391 that 14 bit child pointers can address.
        public int maxIterations = 1 << 16;
        public float epsilon;           // 4 bytes: numerical epsilon
        public float rootSize = 1.0f;   // 4 bytes: size of root voxel
        public float rootX, rootY, rootZ; // 12 bytes: root voxel origin
        public int beamOptimization;    // 4 bytes: 1 to enable beam optimization
        public int contourEnabled;      // 4 bytes: 1 to enable contour extraction
        public int shadowRays;          // 4 bytes: 1 to enable shadow ray optimization
        public int nodeCount;           // 4 bytes: nodes in the node buffer
        public int padding1;            // 4 bytes
        public int padding2;            // 4 bytes
        public int padding3;            // 4 bytes
        public int padding4;            // 4 bytes
        public int padding5;            // 4 bytes
        
        public static final int SIZE_BYTES = 64;
        
        public ByteBuffer toBuffer() {
            ByteBuffer buffer = org.lwjgl.BufferUtils.createByteBuffer(SIZE_BYTES);
            buffer.putInt(maxDepth);
            buffer.putInt(maxIterations);
            buffer.putFloat(epsilon);
            buffer.putFloat(rootSize);
            buffer.putFloat(rootX);
            buffer.putFloat(rootY);
            buffer.putFloat(rootZ);
            buffer.putInt(beamOptimization);
            buffer.putInt(contourEnabled);
            buffer.putInt(shadowRays);
            buffer.putInt(nodeCount);
            buffer.putInt(padding1);
            buffer.putInt(padding2);
            buffer.putInt(padding3);
            buffer.putInt(padding4);
            buffer.putInt(padding5);
            buffer.flip();
            return buffer;
        }
    }
    
    /**
     * Utility class for creating and managing OpenCL buffers.
     */
    public static class BufferUtils {
        
        /**
         * Creates an OpenCL buffer for an array of octree nodes.
         */
        public static long createNodeBuffer(long context, OctreeNode[] nodes, long flags) {
            ByteBuffer hostBuffer = org.lwjgl.BufferUtils.createByteBuffer(
                nodes.length * OctreeNode.SIZE_BYTES);
            
            for (OctreeNode node : nodes) {
                hostBuffer.put(node.toBuffer());
            }
            hostBuffer.flip();
            
            int[] errcode = new int[1];
            long buffer = CL10.clCreateBuffer(context, flags, hostBuffer, errcode);
            
            if (errcode[0] != CL10.CL_SUCCESS) {
                throw new RuntimeException("Failed to create node buffer: " + errcode[0]);
            }
            
            return buffer;
        }
        
        /**
         * Creates an OpenCL buffer for an array of rays.
         */
        public static long createRayBuffer(long context, Ray[] rays, long flags) {
            ByteBuffer hostBuffer = org.lwjgl.BufferUtils.createByteBuffer(
                rays.length * Ray.SIZE_BYTES);
            
            for (Ray ray : rays) {
                hostBuffer.put(ray.toBuffer());
            }
            hostBuffer.flip();
            
            int[] errcode = new int[1];
            long buffer = CL10.clCreateBuffer(context, flags, hostBuffer, errcode);
            
            if (errcode[0] != CL10.CL_SUCCESS) {
                throw new RuntimeException("Failed to create ray buffer: " + errcode[0]);
            }
            
            return buffer;
        }
        
        /**
         * Reads intersection results from an OpenCL buffer.
         */
        public static IntersectionResult[] readResults(long commandQueue, long buffer, int count) {
            ByteBuffer hostBuffer = org.lwjgl.BufferUtils.createByteBuffer(
                count * IntersectionResult.SIZE_BYTES);
            
            int err = CL10.clEnqueueReadBuffer(commandQueue, buffer, true, 0,
                hostBuffer, null, null);
            
            if (err != CL10.CL_SUCCESS) {
                throw new RuntimeException("Failed to read results: " + err);
            }
            
            IntersectionResult[] results = new IntersectionResult[count];
            for (int i = 0; i < count; i++) {
                results[i] = IntersectionResult.fromBuffer(hostBuffer);
            }
            
            return results;
        }
        
        /** {@code clGetContextInfo(CL_CONTEXT_DEVICES)} for one context; a test passes its own. */
        @FunctionalInterface
        interface ContextDevicesQuery {
            int get(PointerBuffer value, PointerBuffer sizeReturn);
        }

        static long firstDevice(ContextDevicesQuery query) {
            try (var stack = org.lwjgl.system.MemoryStack.stackPush()) {
                var size = stack.mallocPointer(1);
                checkContextQuery(query.get(null, size));
                var devices = stack.mallocPointer((int) (size.get(0) / org.lwjgl.system.Pointer.POINTER_SIZE));
                checkContextQuery(query.get(devices, null));
                return devices.get(0);
            }
        }

        private static void checkContextQuery(int error) {
            if (error != CL10.CL_SUCCESS) {
                throw new RuntimeException("Failed to get the context's devices: " + error);
            }
        }

        /**
         * Compiles an OpenCL program from source, for the first device of the context only: a program compiled
         * for a context with several devices has no binary for the others.
         *
         * @throws IllegalArgumentException if the source is empty
         * @throws RuntimeException with the build log if the source does not build
         */
        public static long compileProgram(long context, String source) {
            return compileProgram(context, source, CLBuildLog::read);
        }

        /** How a failed build's log is read; a test passes its own. */
        @FunctionalInterface
        interface BuildLogReader {
            String read(long program, long device);
        }

        static long compileProgram(long context, String source, BuildLogReader buildLog) {
            if (source.isEmpty()) {
                throw new IllegalArgumentException("Program source is empty");
            }
            long device = firstDevice((value, size) -> CL10.clGetContextInfo(context, CL10.CL_CONTEXT_DEVICES,
                                                                            value, size));
            try (var stack = org.lwjgl.system.MemoryStack.stackPush()) {
                var errcode = stack.mallocInt(1);
                long program = ProgramSource.createCLProgram(context, source, errcode);

                if (errcode.get(0) != CL10.CL_SUCCESS) {
                    throw new RuntimeException("Failed to create program: " + errcode.get(0));
                }

                int buildResult = CL10.clBuildProgram(program, stack.pointers(device), "", null, 0);
                if (buildResult != CL10.CL_SUCCESS) {
                    String errorLog;
                    try {
                        errorLog = buildLog.read(program, device);
                    } finally {
                        CL10.clReleaseProgram(program);
                    }
                    throw new RuntimeException("Program compilation failed:\n" + errorLog);
                }

                return program;
            }
        }
    }
}