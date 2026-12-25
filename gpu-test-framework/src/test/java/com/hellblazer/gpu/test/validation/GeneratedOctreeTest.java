package com.hellblazer.luciferase.gpu.test.validation;

import com.hellblazer.luciferase.gpu.test.opencl.ESVODataStructures;
import org.junit.jupiter.api.RepeatedTest;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * The octrees of {@link CrossValidationConverter.TestDataGenerator} are laid out as {@code kernels/esvo_raycast.cl}
 * reads them: child mask in bits 8-15, index of the first child in bits 17-30, leaf mask in bits 0-7.
 */
class GeneratedOctreeTest {

    /** The generator is not seeded, so what is asserted holds for every tree it can make. */
    @RepeatedTest(20)
    void everyNodeButTheRootIsTheChildOfOneNode() {
        var nodes = CrossValidationConverter.TestDataGenerator.generateTestOctree(3, 1.0f);

        assertEquals(0xFF, childMask(nodes[0]), "the root has all eight children");
        var parents = new int[nodes.length];
        for (var node : nodes) {
            int mask = childMask(node);
            if (mask == 0) {
                continue;
            }
            int first = (node.childDescriptor >> 17) & 0x3FFF;
            int child = first;
            for (int octant = 0; octant < 8; octant++) {
                if ((mask & 1 << octant) == 0) {
                    continue;
                }
                assertTrue(child > 0 && child < nodes.length, "child index " + child + " of " + nodes.length);
                assertEquals(childMask(nodes[child]) == 0, (node.childDescriptor & 1 << octant) != 0,
                             "leaf bit of octant " + octant);
                parents[child]++;
                child++;
            }
        }
        for (int i = 1; i < nodes.length; i++) {
            assertEquals(1, parents[i], "parents of node " + i);
        }
    }

    @Test
    void aTreeOfNoDepthIsOneLeaf() {
        var nodes = CrossValidationConverter.TestDataGenerator.generateTestOctree(0, 1.0f);

        assertEquals(1, nodes.length);
        assertEquals(0, childMask(nodes[0]));
        assertEquals(1, nodes[0].attributes, "filled");
    }

    @Test
    void aFirstChildPastFourteenBitsIsRefused() {
        assertEquals(0x3FFF, (CrossValidationConverter.TestDataGenerator.childDescriptor(0x3FFF, 1, 1) >> 17) & 0x3FFF);
        assertThrows(IllegalStateException.class,
                     () -> CrossValidationConverter.TestDataGenerator.childDescriptor(0x4000, 1, 1));
    }

    private static int childMask(ESVODataStructures.OctreeNode node) {
        return (node.childDescriptor >> 8) & 0xFF;
    }
}
