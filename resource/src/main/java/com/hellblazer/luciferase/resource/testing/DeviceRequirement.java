package com.hellblazer.luciferase.resource.testing;

import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/** What a test does when there is no device for it. */
public final class DeviceRequirement {

    /** {@code -Dgpu.test.required=true}: this run is on a GPU host, and a missing device is a failure. */
    public static final String PROPERTY = "gpu.test.required";

    private DeviceRequirement() {
    }

    /** Fails when the switch is on and there is no device; otherwise does nothing. */
    public static void require(boolean available, String reason) {
        if (!available && Boolean.getBoolean(PROPERTY)) {
            fail(reason + " (" + PROPERTY + "=true)");
        }
    }

    /** Skips the test when there is no device, or fails it when the switch is on. */
    public static void assumeDevice(boolean available, String reason) {
        require(available, reason);
        assumeTrue(available, reason);
    }
}
