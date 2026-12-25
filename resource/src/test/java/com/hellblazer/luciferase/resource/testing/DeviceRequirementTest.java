package com.hellblazer.luciferase.resource.testing;

import org.junit.jupiter.api.Test;
import org.opentest4j.TestAbortedException;

import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;

/** A missing device is a skip, or with the switch a failure. Needs no device. */
class DeviceRequirementTest {

    /** What the call threw, under the switch set as given. */
    private static Class<?> thrown(boolean required, Runnable call) {
        var before = System.getProperty(DeviceRequirement.PROPERTY);
        System.setProperty(DeviceRequirement.PROPERTY, Boolean.toString(required));
        try {
            call.run();
            return null;
        } catch (Throwable t) {
            return t instanceof TestAbortedException ? TestAbortedException.class
                   : t instanceof AssertionError ? AssertionError.class : t.getClass();
        } finally {
            if (before == null) {
                System.clearProperty(DeviceRequirement.PROPERTY);
            } else {
                System.setProperty(DeviceRequirement.PROPERTY, before);
            }
        }
    }

    @Test
    void withoutTheSwitchNoDeviceIsASkip() {
        assertEquals(TestAbortedException.class,
                     thrown(false, () -> DeviceRequirement.assumeDevice(false, "no device")));
        assertNull(thrown(false, () -> DeviceRequirement.require(false, "no device")));
    }

    @Test
    void withTheSwitchNoDeviceIsAFailure() {
        assertEquals(AssertionError.class, thrown(true, () -> DeviceRequirement.assumeDevice(false, "no device")));
        assertEquals(AssertionError.class, thrown(true, () -> DeviceRequirement.require(false, "no device")));
    }

    @Test
    void aDeviceThatIsThereChangesNothing() {
        assertNull(thrown(true, () -> DeviceRequirement.assumeDevice(true, "no device")));
        assertNull(thrown(true, () -> DeviceRequirement.require(true, "no device")));
    }

    /** CI disables the device test classes by annotation, which the switch cannot turn into a failure. */
    @Test
    void theSwitchIsNotCombinedWithCi() {
        if (Boolean.getBoolean(DeviceRequirement.PROPERTY)) {
            assertDoesNotThrow(() -> assertNull(System.getenv("CI"),
                                                "unset CI: it disables the device test classes, so this run "
                                                + "would pass without touching a device"));
        }
    }
}
