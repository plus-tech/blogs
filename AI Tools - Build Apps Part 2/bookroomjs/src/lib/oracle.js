import oracledb from 'oracledb';

// Pure-JS Thin mode (no Oracle Instant Client required)
oracledb.outFormat = oracledb.OUT_FORMAT_OBJECT;

const dbConfig = {
  user: process.env.ORACLE_USER || 'demo',
  password: process.env.ORACLE_PASSWORD || '1234',
  connectString: process.env.ORACLE_CONNECT_STRING || 'localhost:1521/xepdb1',
  poolMin: 1,
  poolMax: 10,
  poolIncrement: 1,
};

const globalForOracle = globalThis;

export async function getConnection() {
  if (!globalForOracle.__bookroomOraclePoolPromise) {
    globalForOracle.__bookroomOraclePoolPromise = oracledb.createPool(dbConfig).catch((err) => {
      globalForOracle.__bookroomOraclePoolPromise = null;
      throw err;
    });
  }
  const pool = await globalForOracle.__bookroomOraclePoolPromise;
  return pool.getConnection();
}
