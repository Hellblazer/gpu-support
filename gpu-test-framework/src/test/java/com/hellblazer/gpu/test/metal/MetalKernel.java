package com.hellblazer.luciferase.gpu.test.metal;

import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.Platform;
import org.lwjgl.system.macosx.MacOSXLibrary;
import org.lwjgl.system.macosx.ObjCRuntime;

import java.nio.ByteBuffer;
import java.util.ArrayList;

import static org.lwjgl.system.JNI.*;
import static org.lwjgl.system.MemoryUtil.*;

/**
 * Compiles Metal source and runs one kernel of it, through the Objective-C runtime: bgfx takes only binaries
 * made by its own shader compiler, and cannot read a compute buffer back.
 *
 * <p>arm64 only. The two {@code MTLSize} arguments of the dispatch are structs that arm64 passes by reference;
 * other ABIs pass them differently.
 */
public final class MetalKernel {

    private static final int COMMAND_BUFFER_COMPLETED = 4;

    private final long msgSend;

    private MetalKernel(long msgSend) {
        this.msgSend = msgSend;
    }

    public static boolean supported() {
        return Platform.get() == Platform.MACOSX && Platform.getArchitecture() == Platform.Architecture.ARM64;
    }

    /**
     * Run a kernel over a one-dimensional grid and wait for it.
     *
     * @param source   Metal source
     * @param function the kernel function in it
     * @param threads  the size of the grid
     * @param buffers  bound at their position as buffer index; each is copied to the GPU before the run and
     *                 back afterwards
     */
    public static void run(String source, String function, int threads, ByteBuffer... buffers) {
        var objc = ObjCRuntime.getLibrary();
        var metal = new MetalKernel(objc.getFunctionAddress("objc_msgSend"));
        // a command-line process gets no default device unless CoreGraphics is loaded
        try (var graphics = MacOSXLibrary.create("/System/Library/Frameworks/CoreGraphics.framework");
             var framework = MacOSXLibrary.create("/System/Library/Frameworks/Metal.framework")) {
            long pool = invokeP(objc.getFunctionAddress("objc_autoreleasePoolPush"));
            var owned = new ArrayList<Long>();
            try {
                long device = invokeP(framework.getFunctionAddress("MTLCreateSystemDefaultDevice"));
                require(device, "default device");
                owned.add(device);
                metal.dispatch(device, owned, source, function, threads, buffers);
            } finally {
                for (int i = owned.size() - 1; i >= 0; i--) {
                    invokePPV(owned.get(i), selector("release"), metal.msgSend);
                }
                invokePV(pool, objc.getFunctionAddress("objc_autoreleasePoolPop"));
            }
        }
    }

    private void dispatch(long device, ArrayList<Long> owned, String source, String function, int threads,
                          ByteBuffer[] buffers) {
        var error = memCallocPointer(1);
        try {
            long library = invokePPPPPP(device, selector("newLibraryWithSource:options:error:"), string(source), 0L,
                                        memAddress(error), msgSend);
            require(library, "library: " + describe(error.get(0)));
            owned.add(library);

            long kernel = send(library, "newFunctionWithName:", string(function));
            require(kernel, "function " + function);
            owned.add(kernel);

            long pipeline = invokePPPPP(device, selector("newComputePipelineStateWithFunction:error:"), kernel,
                                        memAddress(error), msgSend);
            require(pipeline, "pipeline: " + describe(error.get(0)));
            owned.add(pipeline);
        } finally {
            memFree(error);
        }
        long pipeline = owned.get(owned.size() - 1);

        long queue = send(device, "newCommandQueue");
        require(queue, "command queue");
        owned.add(queue);

        var shared = new long[buffers.length];
        for (int i = 0; i < buffers.length; i++) {
            // resource options 0: storage shared with the CPU
            shared[i] = invokePPPPP(device, selector("newBufferWithLength:options:"), buffers[i].remaining(), 0L,
                                    msgSend);
            require(shared[i], "buffer " + i);
            owned.add(shared[i]);
            memCopy(memAddress(buffers[i]), send(shared[i], "contents"), buffers[i].remaining());
        }

        long commands = send(queue, "commandBuffer");
        require(commands, "command buffer");
        long encoder = send(commands, "computeCommandEncoder");
        require(encoder, "command encoder");

        invokePPPV(encoder, selector("setComputePipelineState:"), pipeline, msgSend);
        for (int i = 0; i < shared.length; i++) {
            invokePPPPPV(encoder, selector("setBuffer:offset:atIndex:"), shared[i], 0L, i, msgSend);
        }
        try (var stack = MemoryStack.stackPush()) {
            var grid = stack.longs(threads, 1, 1);
            var group = stack.longs(1, 1, 1);
            invokePPPPV(encoder, selector("dispatchThreads:threadsPerThreadgroup:"), memAddress(grid),
                        memAddress(group), msgSend);
        }
        invokePPV(encoder, selector("endEncoding"), msgSend);
        invokePPV(commands, selector("commit"), msgSend);
        invokePPV(commands, selector("waitUntilCompleted"), msgSend);

        long status = send(commands, "status");
        if (status != COMMAND_BUFFER_COMPLETED) {
            throw new IllegalStateException("Metal command buffer ended with status " + status);
        }
        for (int i = 0; i < buffers.length; i++) {
            memCopy(send(shared[i], "contents"), memAddress(buffers[i]), buffers[i].remaining());
        }
    }

    private long send(long receiver, String message) {
        return invokePPP(receiver, selector(message), msgSend);
    }

    private long send(long receiver, String message, long argument) {
        return invokePPPP(receiver, selector(message), argument, msgSend);
    }

    /** An autoreleased NSString. */
    private long string(String text) {
        var utf8 = memUTF8(text);
        try {
            return send(ObjCRuntime.objc_getClass("NSString"), "stringWithUTF8String:", memAddress(utf8));
        } finally {
            memFree(utf8);
        }
    }

    private String describe(long nsError) {
        return nsError == 0 ? "no error given" : memUTF8(send(send(nsError, "localizedDescription"), "UTF8String"));
    }

    private static long selector(String name) {
        return ObjCRuntime.sel_registerName(name);
    }

    private static void require(long object, String what) {
        if (object == 0) {
            throw new IllegalStateException("Metal gave no " + what);
        }
    }
}
