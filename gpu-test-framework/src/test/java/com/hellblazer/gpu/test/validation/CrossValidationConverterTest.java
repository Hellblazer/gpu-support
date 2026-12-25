package com.hellblazer.luciferase.gpu.test.validation;

import com.hellblazer.luciferase.gpu.test.opencl.ESVODataStructures;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;

/** Needs no device. */
class CrossValidationConverterTest {

    @Test
    void aLeafConvertsBothWays() {
        var gl = new CrossValidationConverter.GLOctreeNode();
        gl.childPointer = 3 << 8; // no child mask: the upper bits point at nothing
        gl.contourIndex = 4;
        gl.density = 0.5f;
        gl.attributes = 7;

        var cl = CrossValidationConverter.convertGLToCLNodes(new CrossValidationConverter.GLOctreeNode[] { gl })[0];

        assertArrayEquals(new int[] { 0, 4, 7 }, new int[] { cl.childDescriptor, cl.contourPointer, cl.attributes });
        assertEquals(0.5f, cl.maxValue);

        cl.childDescriptor = 0xFF; // a voxel as a builder marks it: leaf mask, no child mask
        var back = CrossValidationConverter.convertCLToGLNodes(new ESVODataStructures.OctreeNode[] { cl })[0];

        assertArrayEquals(new int[] { 0, 4, 7 }, new int[] { back.childPointer, back.contourIndex, back.attributes });
        assertEquals(0.5f, back.density);
    }

    /** The GL format has no defined child pointer, so there is nothing right to make of a node with children. */
    @Test
    void aNodeWithChildrenIsRefused() {
        var gl = new CrossValidationConverter.GLOctreeNode();
        gl.childPointer = 1 << 8 | 0x01;
        assertThrows(UnsupportedOperationException.class,
                     () -> CrossValidationConverter.convertGLToCLNodes(
                     new CrossValidationConverter.GLOctreeNode[] { gl }));

        var tree = CrossValidationConverter.TestDataGenerator.generateTestOctree(1, 1.0f);
        assertThrows(UnsupportedOperationException.class, () -> CrossValidationConverter.convertCLToGLNodes(tree));
        assertThrows(UnsupportedOperationException.class,
                     () -> CrossValidationConverter.createGLBufferFromCLNodes(tree));
    }

    @Test
    void anIncompleteResultIsNotAHit() {
        var results = CrossValidationConverter.convertCLToGLResults(
        new ESVODataStructures.IntersectionResult[] { result(ESVODataStructures.IntersectionResult.INCOMPLETE, 1) });

        assertFalse(results[0].hit);
    }

    @Test
    void anIncompleteResultMatchesNothing() {
        var gl = new CrossValidationConverter.GLIntersectionResult(); // a miss

        var validation = CrossValidationConverter.validateResults(
        new CrossValidationConverter.GLIntersectionResult[] { gl },
        new ESVODataStructures.IntersectionResult[] { result(ESVODataStructures.IntersectionResult.INCOMPLETE, 1) },
        1e-3f);

        assertFalse(validation.isValid());
        assertEquals(0, validation.passedTests);
    }

    @Test
    void aRayWithAMismatchHasNotPassed() {
        var cl = new ESVODataStructures.IntersectionResult[] { result(1, 1), result(1, 2), result(1, 3) };
        var gl = CrossValidationConverter.convertCLToGLResults(cl);
        gl[1].t += 1;             // one mismatch
        gl[2].voxelData += 1;     // two on one ray
        gl[2].normal[0] += 1;

        var validation = CrossValidationConverter.validateResults(gl, cl, 1e-3f);

        assertEquals(1, validation.passedTests);
        assertEquals(3, validation.mismatches.size());
        assertEquals(3, validation.totalTests);
    }

    private static ESVODataStructures.IntersectionResult result(int hit, int voxel) {
        var result = new ESVODataStructures.IntersectionResult();
        result.hit = hit;
        result.t = 1;
        result.normalX = -1;
        result.voxelValue = voxel;
        return result;
    }
}
