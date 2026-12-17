import assert from 'node:assert/strict';
import test from 'node:test';
import { BadRequestError, NotFoundError } from '../src/lib/errors.js';
import { createBookingService } from '../src/lib/bookingService.js';

function createStubRepo(bookings = []) {
  return {
    insertCalled: false,
    deletedId: null,
    async findOverlappingRange() {
      return bookings;
    },
    async findById(id) {
      return bookings.find((b) => b.id === id) || null;
    },
    async insert(booking) {
      this.insertCalled = true;
      return { id: 1, ...booking, createdAt: '2026-12-14T17:45:00' };
    },
    async deleteById(id) {
      this.deletedId = id;
      return 1;
    },
  };
}

test('getDailyGuestSummary aggregates guest counts per date', async () => {
  const bookings = [
    {
      id: 1,
      guestName: '高橋 健太',
      phoneNumber: '090-1234-5678',
      checkInDate: '2026-12-14',
      checkOutDate: '2026-12-16',
      guestCount: 2,
      createdAt: '2026-12-14T17:00:00',
    },
    {
      id: 2,
      guestName: '鈴木 美咲',
      phoneNumber: '080-9876-5432',
      checkInDate: '2026-12-15',
      checkOutDate: '2026-12-17',
      guestCount: 1,
      createdAt: '2026-12-14T17:05:00',
    },
  ];

  const service = createBookingService(createStubRepo(bookings));
  const summary = await service.getDailyGuestSummary('2026-12-14', '2026-12-16');

  assert.equal(summary.length, 3);
  assert.equal(summary[0].date, '2026-12-14');
  assert.equal(summary[0].guestCount, 2);
  assert.equal(summary[1].date, '2026-12-15');
  assert.equal(summary[1].guestCount, 3);
  assert.equal(summary[2].date, '2026-12-16');
  assert.equal(summary[2].guestCount, 1);
});

test('registerBooking rejects invalid date range without calling insert', async () => {
  const repo = createStubRepo();
  const service = createBookingService(repo);

  await assert.rejects(
    () =>
      service.registerBooking({
        guestName: '田中 一郎',
        phoneNumber: '090-0000-0000',
        checkInDate: '2026-12-15',
        checkOutDate: '2026-12-15',
        guestCount: 1,
      }),
    BadRequestError
  );

  assert.equal(repo.insertCalled, false);
});

test('deleteBooking throws NotFoundError when booking does not exist', async () => {
  const service = createBookingService(createStubRepo([]));

  await assert.rejects(() => service.deleteBooking(999), NotFoundError);
});
