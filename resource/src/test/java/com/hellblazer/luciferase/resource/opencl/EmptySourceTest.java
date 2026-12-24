package com.hellblazer.luciferase.resource.opencl;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

/** An empty source is refused before OpenCL is called, so this needs no device. */
class EmptySourceTest {

    @Test
    void programHandleRefusesAnEmptySource() {
        var failure = assertThrows(IllegalArgumentException.class,
                                   () -> CLProgramHandle.createFromSource(0L, ""));
        assertEquals("Program source is empty", failure.getMessage());
    }
}
