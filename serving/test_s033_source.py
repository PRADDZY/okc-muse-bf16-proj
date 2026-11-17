"""Check the scope and dependency ordering of the small-route fusion."""
import unittest
from serving import build_s033 as build


class SourceContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parent, cls.sources = build.plan()
        cls.original = cls.parent.sources[build.KERNEL]
        cls.kernel = cls.sources[build.KERNEL]

    def test_only_kernel_and_cache_identity_change(self):
        changed = {p for p in self.sources if self.sources[p] != self.parent.sources[p]}
        self.assertEqual(changed, {build.KERNEL, build.OP})
        self.assertEqual(self.original[:self.original.index('// ---- route list kernels ----')],
                         self.kernel[:self.kernel.index('// ---- route list kernels ----')])
        self.assertEqual(self.original[self.original.index('  Maps mp;'):],
                         self.kernel[self.kernel.index('  Maps mp;'):])

    def test_shared_gather_body_is_byte_identical(self):
        marker = '  const int n = meta[m_start(E)'
        original = self.original[self.original.index(marker):self.original.index('// out[t] = scale')]
        helper = self.kernel[self.kernel.index(marker):self.kernel.index('__global__ void __launch_bounds__(256) gather_k(')]
        self.assertEqual(original, helper)

    def test_shared_planner_body_is_byte_identical(self):
        start = self.original.index('  for (int i = threadIdx.x; i < meta_words;')
        end = self.original.index('// The routed rows of x')
        expected = self.original[start:end]
        actual = self.kernel[self.kernel.index('  for (int i = threadIdx.x; i < meta_words;'):
                             self.kernel.index('__global__ void __launch_bounds__(1024) front_small_k(')]
        self.assertEqual(expected, actual)

    def test_scatter_is_published_and_debug_fill_precedes_fused_copy(self):
        start = self.kernel.index('__global__ void __launch_bounds__(1024) front_gather_k(')
        end = self.kernel.index('// out[t] = scale', start)
        fused = self.kernel[start:end]
        self.assertLess(fused.index('front_small('), fused.index('__syncthreads();'))
        self.assertLess(fused.index('__syncthreads();'), fused.index('gather_rows('))
        self.assertLess(fused.index('debug_delay();'), fused.index('gather_rows('))
        self.assertNotIn('GDC_WAIT()', fused)
        self.assertLess(self.kernel.index('cudaMemsetAsync(a.data_ptr()'),
                        self.kernel.index('  if (fuse_front_gather)'))

    def test_boundaries_are_generic_and_fixed(self):
        self.assertIn('kFrontGatherMaxRoutes = 32;', self.kernel)
        self.assertIn('kFrontGatherMaxBytes = 64 * 1024;', self.kernel)
        self.assertIn('r <= kFrontGatherMaxRoutes && r * h * 2 <= kFrontGatherMaxBytes', self.kernel)
        self.assertIn('if (!fuse_front_gather) LaunchKernel(', self.kernel)
        self.assertNotIn('cudaMemcpy', self.kernel)


if __name__ == '__main__':
    unittest.main()
