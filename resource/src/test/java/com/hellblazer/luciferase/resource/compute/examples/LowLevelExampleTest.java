package com.hellblazer.luciferase.resource.compute.examples;

import com.hellblazer.luciferase.resource.compute.opencl.OpenCLContext;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.DisabledIfEnvironmentVariable;
import org.lwjgl.PointerBuffer;
import org.lwjgl.opencl.CL10;
import org.lwjgl.system.MemoryStack;

import java.io.ByteArrayOutputStream;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;

import static com.hellblazer.luciferase.resource.testing.DeviceRequirement.assumeDevice;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** That {@link LowLevelExample} runs, as it would in a JVM of its own. */
class LowLevelExampleTest {

    @BeforeEach
    @AfterEach
    void reset() {
        OpenCLContext.testReset();
    }

    private static String run() throws Exception {
        var captured = new ByteArrayOutputStream();
        var original = System.out;
        System.setOut(new PrintStream(captured, true, StandardCharsets.UTF_8));
        try {
            LowLevelExample.main(new String[0]);
        } finally {
            System.setOut(original);
        }
        return captured.toString(StandardCharsets.UTF_8);
    }

    @Test
    @DisabledIfEnvironmentVariable(named = "CI", matches = "true", disabledReason = "OpenCL not available in CI")
    void itComputesOnTheDevice() throws Exception {
        try (var stack = MemoryStack.stackPush()) {
            var platforms = stack.mallocInt(1);
            assumeDevice(CL10.clGetPlatformIDs((PointerBuffer) null, platforms) == CL10.CL_SUCCESS
                       && platforms.get(0) > 0, "OpenCL not available");
        }

        var output = run();

        assertTrue(output.contains("Result:  [18, 27, 36, 45, 54, 63, 72, 81]"), output);
    }

    @Test
    void itSaysWhyWhenItCannot() throws Exception {
        var before = System.getProperty("gpu.disable");
        System.setProperty("gpu.disable", "true");
        try {
            var output = run();

            assertTrue(output.contains("OpenCL not available") && output.contains("gpu.disable"), output);
        } finally {
            if (before == null) {
                System.clearProperty("gpu.disable");
            } else {
                System.setProperty("gpu.disable", before);
            }
        }
    }
}
