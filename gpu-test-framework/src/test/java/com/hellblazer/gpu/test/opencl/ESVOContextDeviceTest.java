package com.hellblazer.luciferase.gpu.test.opencl;

import org.junit.jupiter.api.Test;
import org.lwjgl.opencl.CL10;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

/** What compileProgram does with its source and its context's devices. Needs no OpenCL device. */
class ESVOContextDeviceTest {

    @Test
    void takesTheFirstOfSeveralDevices() {
        assertEquals(11L, ESVODataStructures.BufferUtils.firstDevice(context(11L, 22L, 33L)));
    }

    @Test
    void failsWhenOpenCLRefusesTheQuery() {
        assertThrows(RuntimeException.class,
                     () -> ESVODataStructures.BufferUtils.firstDevice((value, sizeReturn) -> CL10.CL_INVALID_CONTEXT));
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

    @Test
    void refusesAnEmptySource() {
        assertThrows(IllegalArgumentException.class, () -> ESVODataStructures.BufferUtils.compileProgram(0L, ""));
    }
}
