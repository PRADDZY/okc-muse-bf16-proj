import Lake
open Lake DSL

package exceptionFreeDecode where
  version := v!"0.1.0"

@[default_target]
lean_lib DecodeModel where
  roots := #[`DecodeModel]
  srcDir := "."