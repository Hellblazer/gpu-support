package com.hellblazer.luciferase.gpu.test.opencl;

import org.junit.jupiter.api.Test;
import org.lwjgl.opencl.CL10;
import org.lwjgl.system.Pointer;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

/** What compileProgram does with its source and its context's devices. Needs no OpenCL device. */
class ESVOContextDeviceTest {

    @Test
    void takesTheFirstOfSeveralDevices() {
        assertEquals(11L, ESVODataStructures.BufferUtils.firstDevice(context(11L, 22L, 33L)));
    }

    @Test
    void failsWhenOpenCLRefusesTheSizeQuery() {
        assertRefused((value, sizeReturn) -> {
            if (sizeReturn != null) {
                sizeReturn.put(0, 0);
            }
            return CL10.CL_INVALID_CONTEXT;
        });
    }

    @Test
    void failsWhenOpenCLRefusesTheDeviceQuery() {
        assertRefused((value, sizeReturn) -> {
            if (value == null) {
                sizeReturn.put(0, Pointer.POINTER_SIZE);
                return CL10.CL_SUCCESS;
            }
            return CL10.CL_INVALID_CONTEXT;
        });
    }

    /** Any RuntimeException would not do: reading a device that is not there throws one too. */
    private static void assertRefused(ESVODataStructures.BufferUtils.ContextDevicesQuery query) {
        var failure = assertThrows(RuntimeException.class, () -> ESVODataStructures.BufferUtils.firstDevice(query));
        assertEquals("Failed to get the context's devices: " + CL10.CL_INVALID_CONTEXT, failure.getMessage());
    }

    @Test
    void refusesAnEmptySource() {
        var failure = assertThrows(IllegalArgumentException.class,
                                   () -> ESVODataStructures.BufferUtils.compileProgram(0L, ""));
        assertEquals("Program source is empty", failure.getMessage());
    }

    /** A context holding these devices, which refuses a buffer too small for all of them, as OpenCL does. */
    private static ESVODataStructures.BufferUtils.ContextDevicesQuery context(long... devices) {
        return (value, sizeReturn) -> {
            if (value != null) {
                if (value.remaining() < devices.length) {
                    return CL10.CL_INVALID_VALUE;
                }
                for (int i = 0; i < devices.length; i++) {
                    value.put(value.position() + i, devices[i]);
                }
            }
            if (sizeReturn != null) {
                sizeReturn.put(0, (long) devices.length * org.lwjgl.system.Pointer.POINTER_SIZE);
            }
            return CL10.CL_SUCCESS;
        };
    }
}
