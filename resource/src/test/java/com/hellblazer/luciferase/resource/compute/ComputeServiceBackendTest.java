package com.hellblazer.luciferase.resource.compute;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;

/** Which backend {@link ComputeService} says it has: it runs OpenCL kernels only. Needs no OpenCL device. */
class ComputeServiceBackendTest {

    @Test
    void aMetalSelectionIsReportedAsOpenCL() {
        assertEquals(GPUBackend.OPENCL, ComputeService.runnable(GPUBackend.METAL, () -> true));
    }

    /** A Mac without OpenCL: the selector still says METAL. */
    @Test
    void aGpuSelectionWithoutOpenCLIsTheCpu() {
        assertEquals(GPUBackend.CPU_FALLBACK, ComputeService.runnable(GPUBackend.METAL, () -> false));
        assertEquals(GPUBackend.CPU_FALLBACK, ComputeService.runnable(GPUBackend.OPENCL, () -> false));
    }

    @Test
    void theCpuFallbackStaysWhatItIs() {
        assertEquals(GPUBackend.CPU_FALLBACK, ComputeService.runnable(GPUBackend.CPU_FALLBACK, () -> true));
    }

    /**
     * The singleton with {@code gpu.disable}, which the backend selector does not read. On a Mac the selector says
     * METAL; in CI it already says CPU, so only a Mac off CI can fail this.
     */
    @Test
    void aDisabledGpuIsNotClaimed() {
        var before = System.getProperty("gpu.disable");
        System.setProperty("gpu.disable", "true");
        ComputeService.testReset();
        try {
            var service = ComputeService.getInstance();

            assertEquals(GPUBackend.CPU_FALLBACK, service.getBackend());
            assertFalse(service.isGPUAvailable());
            var refused = assertThrows(IllegalStateException.class,
                                       () -> service.createOperation("any", "", "any"));
            assertEquals("GPU not available for custom operations", refused.getMessage());
        } finally {
            if (before == null) {
                System.clearProperty("gpu.disable");
            } else {
                System.setProperty("gpu.disable", before);
            }
            ComputeService.testReset();
        }
    }
}
