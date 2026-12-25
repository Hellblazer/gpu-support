package com.hellblazer.luciferase.resource.opencl;

import com.hellblazer.luciferase.resource.compute.ComputeKernel.KernelCompilationException;
import com.hellblazer.luciferase.resource.compute.opencl.OpenCLContext;
import com.hellblazer.luciferase.resource.compute.opencl.OpenCLKernel;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.DisabledIfEnvironmentVariable;

import java.util.List;

import static com.hellblazer.luciferase.resource.testing.DeviceRequirement.assumeDevice;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Failed builds with a large log, and kernel names, on a real device. Skipped where {@code CI=true} and
 * where there is no OpenCL.
 */
@DisabledIfEnvironmentVariable(named = "CI", matches = "true", disabledReason = "OpenCL not available in CI")
class BuildLogGPUTest {

    /** More than the LWJGL stack this module's tests run with (128 KiB). */
    private static final int LARGE = 128 * 1024;

    private static OpenCLContext context;

    @BeforeAll
    static void acquireContext() {
        try {
            context = OpenCLContext.getInstance();
            context.acquire();
        } catch (Throwable e) {
            context = null;
        }
        assumeDevice(context != null, "no OpenCL");
    }

    @Test
    void openCLKernelReportsALargeBuildLog() {
        try (var kernel = OpenCLKernel.create("broken")) {
            var failure = assertThrows(KernelCompilationException.class,
                                       () -> kernel.compile(brokenWithALargeLog(), "broken"));

            assertTrue(failure.getMessage().startsWith("OpenCL kernel compilation failed:\n"),
                       failure.getMessage().lines().findFirst().orElse(""));
            assertTrue(failure.getMessage().length() > LARGE, "log of " + failure.getMessage().length());
            assertFalse(failure.getMessage().contains("\0"), "message holds the terminator");
        }
    }

    @Test
    void programHandleReportsALargeBuildLog() {
        try (var program = CLProgramHandle.createFromSource(context.getContext(), brokenWithALargeLog(),
                                                            List.of(context.getDevice()), "")) {
            var failure = assertThrows(RuntimeException.class, program::build);

            assertEquals("OpenCL error: -11", failure.getMessage());
            var log = program.getBuildLog(context.getDevice());
            assertTrue(log.length() > LARGE, "log of " + log.length());
            assertFalse(log.contains("\0"), "log holds the terminator");
        }
    }

    @Test
    void openCLKernelRefusesAnEmptySource() {
        try (var kernel = OpenCLKernel.create("empty")) {
            var failure = assertThrows(KernelCompilationException.class, () -> kernel.compile("", "main"));

            var cause = assertInstanceOf(IllegalArgumentException.class, failure.getCause());
            assertEquals("Kernel source is empty", cause.getMessage());
        }
    }

    @Test
    void programHandleReturnsItsKernelNames() {
        var source = """
            __kernel void first(__global int* v) { v[0] = 1; }
            __kernel void second(__global int* v) { v[0] = 2; }
            """;
        try (var program = CLProgramHandle.createFromSource(context.getContext(), source,
                                                            List.of(context.getDevice()), "")) {
            program.build();

            assertEquals(List.of("first", "second"), program.getKernelNames().stream().sorted().toList());
        }
    }

    private static String brokenWithALargeLog() {
        return ("#warning " + "x".repeat(200) + "\n").repeat(800) + "__kernel void broken( {\n";
    }
}
