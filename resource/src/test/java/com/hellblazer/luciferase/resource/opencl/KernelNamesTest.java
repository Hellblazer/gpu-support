package com.hellblazer.luciferase.resource.opencl;

import org.junit.jupiter.api.Test;
import org.lwjgl.opencl.CL10;

import java.util.List;
import java.util.stream.Collectors;
import java.util.stream.IntStream;

import static java.nio.charset.StandardCharsets.UTF_8;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** How CLProgramHandle reads the semicolon-separated kernel names. Needs no OpenCL device. */
class KernelNamesTest {

    @Test
    void readsNamesLargerThanTheLwjglStack() {
        var expected = IntStream.range(0, 20_000).mapToObj(i -> "kernel_" + i).toList();
        var stored = expected.stream().collect(Collectors.joining(";", "", "\0"));
        assertTrue(stored.length() > 128 * 1024, "only " + stored.length() + " bytes");

        assertEquals(expected, CLProgramHandle.kernelNames(holding(stored)));
    }

    @Test
    void isEmptyForAProgramWithNoKernels() {
        assertEquals(List.of(), CLProgramHandle.kernelNames(holding("\0")));
    }

    private static CLBuildLog.Query holding(String stored) {
        var bytes = stored.getBytes(UTF_8);
        return (value, sizeReturn) -> {
            if (sizeReturn != null) {
                sizeReturn.put(0, bytes.length);
            }
            if (value != null) {
                value.duplicate().put(bytes);
            }
            return CL10.CL_SUCCESS;
        };
    }
}
