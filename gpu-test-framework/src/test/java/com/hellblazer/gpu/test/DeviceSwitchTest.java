package com.hellblazer.luciferase.gpu.test;

import com.hellblazer.luciferase.resource.testing.DeviceRequirement;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertNull;

/**
 * CI disables the device test classes by annotation, which {@code -Dgpu.test.required=true} cannot turn into a
 * failure; resource has the same guard for a run of it alone. Needs no device.
 */
class DeviceSwitchTest {

    @Test
    void theSwitchIsNotCombinedWithCi() {
        if (Boolean.getBoolean(DeviceRequirement.PROPERTY)) {
            assertNull(System.getenv("CI"), "unset CI: it disables the device test classes, so this run would pass "
                                            + "without touching a device");
        }
    }
}
