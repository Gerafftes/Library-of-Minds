use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AddressError;

impl fmt::Display for AddressError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("Enter an unsigned 64-bit address in decimal or 0x hexadecimal.")
    }
}

impl std::error::Error for AddressError {}

pub fn parse_address(address: &str) -> Result<u64, AddressError> {
    let address = address.trim();
    if let Some(hex) = address
        .strip_prefix("0x")
        .or_else(|| address.strip_prefix("0X"))
    {
        if hex.starts_with('+') {
            return Err(AddressError);
        }
        u64::from_str_radix(hex, 16).map_err(|_| AddressError)
    } else {
        address.parse().map_err(|_| AddressError)
    }
}

pub fn random_address() -> Result<u64, getrandom::Error> {
    getrandom::u64()
}
